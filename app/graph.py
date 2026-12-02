"""LangGraph RAG workflow with NeMo Guardrails, Pinecone retrieval, Gemini LLM, and Rius tracing."""

from __future__ import annotations

from collections.abc import Sequence
import re
from typing import Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from app.config import settings
from app.guardrails import guardrails
from app.models import models
from app.observability import observability
from app.vector import vector_store

_SYSTEM_PROMPT = (
    "You are Atlas Enterprise AI, an enterprise knowledge assistant.\n"
    "Answer the user's question using ONLY the numbered evidence passages below.\n"
    "Cite supporting passage numbers inline like [1], [2].\n"
    "If the evidence does not support an answer, say so clearly and do not guess."
)

_GREETING_SYSTEM_PROMPT = (
    "You are Atlas Enterprise AI, a polite and concise enterprise knowledge assistant.\n"
    "Respond naturally to the user's greeting or conversational pleasantry in 1-2 sentences, "
    "and invite them to ask questions about their organization's documents."
)

_GREETING_RE = re.compile(
    r"^\s*(?:"
    r"hi+|hello+|hey+|hola|namaste|greetings|"
    r"good\s+(?:morning|afternoon|evening|day)|"
    r"how\s+(?:are\s+you|is\s+it\s+going|do\s+you\s+do)|"
    r"what(?:'s|\s+is)\s+up|"
    r"thanks?(?:\s+you)?|thank\s+you(?:\s+(?:so|very)\s+much)?|"
    r"bye+|goodbye|see\s+you|"
    r"who\s+are\s+you|what\s+can\s+you\s+do"
    r")(?:[\s,!?.]*)$",
    re.I,
)


def _is_conversational_greeting(text: str) -> bool:
    return bool(_GREETING_RE.match(text or ""))


class State(TypedDict, total=False):
    question: str
    principal: Any
    passages: list[dict[str, Any]]
    answer: str
    sources: list[dict[str, Any]]
    status: str
    history: list[Any]


def _extract_principal(principal: Any) -> tuple[str | None, list[str] | None, str | None]:
    """Extract (tenant_id, allowed_groups, subject) from an object or mapping."""
    if principal is None:
        return None, None, None
    if isinstance(principal, dict):
        tenant = principal.get("tenant_id") or principal.get("tenant")
        groups = principal.get("allowed_groups")
        if groups is None:
            groups = principal.get("groups")
        subject = principal.get("subject") or principal.get("sub") or principal.get("user_id")
    else:
        tenant = getattr(principal, "tenant_id", None) or getattr(principal, "tenant", None)
        groups = getattr(principal, "allowed_groups", None)
        if groups is None:
            groups = getattr(principal, "groups", None)
        subject = (
            getattr(principal, "subject", None)
            or getattr(principal, "sub", None)
            or getattr(principal, "user_id", None)
        )
    normalized_groups = list(groups) if groups is not None else None
    return tenant, normalized_groups, subject


def _normalize_role(raw_role: Any) -> str:
    role = str(raw_role or "").strip().lower()
    if role in {"human", "user"}:
        return "user"
    if role in {"ai", "assistant"}:
        return "assistant"
    return role


def _message_role_and_content(msg: Any) -> tuple[str, str]:
    if isinstance(msg, BaseMessage):
        content = getattr(msg, "text", None) or str(msg.content)
        return _normalize_role(msg.type), content
    if isinstance(msg, dict):
        return _normalize_role(msg.get("role", "")), str(msg.get("content", ""))
    if isinstance(msg, tuple) and len(msg) == 2:
        return _normalize_role(msg[0]), str(msg[1])
    return "", str(msg)


def _hit_page(metadata: dict[str, Any]) -> int:
    if metadata.get("page") is not None:
        return int(metadata["page"])
    if metadata.get("chunk_index") is not None:
        return int(metadata["chunk_index"]) + 1
    return 1


def _extract_response_text(response: Any) -> str:
    text = getattr(response, "text", None)
    if isinstance(text, str) and text:
        return text
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block["text"]
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        ]
        if parts:
            return "".join(parts)
    return str(content)


def guard(s: State) -> dict[str, Any]:
    """Run Colang input guardrails on the user's question."""
    _, _, subject = _extract_principal(s.get("principal"))
    res = guardrails().check_input(s["question"], user_id=subject)
    if not res.allowed:
        return {
            "answer": res.message,
            "sources": [],
            "status": res.status,
        }
    return {"question": res.message or s["question"], "status": "ok"}


def route_after_guard(s: State) -> str:
    """Route blocked inputs to END, greetings to greeting, and queries to retrieve."""
    if s.get("status", "ok") != "ok":
        return "blocked"
    if _is_conversational_greeting(s.get("question", "")):
        return "greeting"
    return "retrieve"


def greeting(s: State) -> dict[str, Any]:
    """Respond warmly to normal greetings without requiring document evidence."""
    prompt_messages: list[BaseMessage] = [
        SystemMessage(content=_GREETING_SYSTEM_PROMPT),
        HumanMessage(content=s["question"]),
    ]
    response = models().llm.invoke(prompt_messages)
    return {
        "answer": _extract_response_text(response),
        "sources": [],
        "status": "answered",
    }


def retrieve(s: State) -> dict[str, Any]:
    """Embed the query and search Pinecone with tenant and group ACL filters."""
    tenant_id, allowed_groups, _ = _extract_principal(s.get("principal"))
    history = s.get("history", [])
    prior_questions = [
        content
        for msg in history
        for role, content in [_message_role_and_content(msg)]
        if role == "user" and content
    ]
    query = (
        f"{prior_questions[-1]}\nFollow-up: {s['question']}"
        if prior_questions
        else s["question"]
    )

    cfg = settings()
    hits = vector_store().similarity_search(
        query,
        tenant_id=tenant_id,
        allowed_groups=allowed_groups,
        min_score=cfg.min_relevance,
    )
    sources = [
        {
            "index": i + 1,
            "document_id": h["metadata"].get("document_id", ""),
            "title": h["metadata"].get("title", ""),
            "page": _hit_page(h["metadata"]),
            "excerpt": h["metadata"].get("text", "")[:320],
        }
        for i, h in enumerate(hits)
    ]
    return {"passages": hits, "sources": sources}


def route(s: State) -> str:
    """Route to generation when supporting passages exist, otherwise no_evidence."""
    return "generate" if s.get("passages") else "no_evidence"


def no_evidence(s: State) -> dict[str, Any]:
    return {
        "answer": "I could not find supporting evidence in documents you are authorized to access.",
        "status": "no_evidence",
    }


def _build_llm_messages(
    question: str, evidence: str, history: Sequence[Any]
) -> list[BaseMessage]:
    max_history = settings().memory_turns * 2
    recent = list(history)[-max_history:] if max_history > 0 else []

    messages: list[BaseMessage] = [SystemMessage(content=_SYSTEM_PROMPT)]
    for msg in recent:
        role, content = _message_role_and_content(msg)
        if not content:
            continue
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))

    messages.append(
        HumanMessage(content=f"Evidence:\n{evidence}\n\nQuestion: {question}")
    )
    return messages


def generate(s: State) -> dict[str, Any]:
    """Generate a grounded answer from retrieved passages using the Gemini LLM."""
    evidence = "\n\n".join(
        f'[{i + 1}] {h["metadata"].get("title", "Document")}, '
        f'page {_hit_page(h["metadata"])}: {h["metadata"].get("text", "")}'
        for i, h in enumerate(s["passages"])
    )
    prompt_messages = _build_llm_messages(
        s["question"], evidence, s.get("history", [])
    )
    response = models().llm.invoke(prompt_messages)
    return {"answer": _extract_response_text(response), "status": "answered"}


def validate(s: State) -> dict[str, Any]:
    """Run Colang output guardrails on the generated answer."""
    _, _, subject = _extract_principal(s.get("principal"))
    res = guardrails().check_output(s["question"], s["answer"], user_id=subject)
    if not res.allowed:
        return {
            "answer": res.message,
            "sources": [],
            "status": res.status,
        }
    return {"answer": res.message or s["answer"], "status": s.get("status", "answered")}


def make_graph():
    """Build and compile the guarded enterprise RAG LangGraph."""
    g = StateGraph(State)
    for name, fn in (
        ("guard", guard),
        ("greeting", greeting),
        ("retrieve", retrieve),
        ("no_evidence", no_evidence),
        ("generate", generate),
        ("validate", validate),
    ):
        g.add_node(name, fn)

    g.add_edge(START, "guard")
    g.add_conditional_edges(
        "guard",
        route_after_guard,
        {"retrieve": "retrieve", "greeting": "greeting", "blocked": END},
    )
    g.add_edge("greeting", "validate")
    g.add_conditional_edges(
        "retrieve",
        route,
        {"generate": "generate", "no_evidence": "no_evidence"},
    )
    g.add_edge("generate", "validate")
    g.add_edge("validate", END)
    g.add_edge("no_evidence", END)
    return g.compile()


graph = make_graph()


def chat(p: Any, question: str, history: list[Any] | None = None) -> dict[str, Any]:
    """Execute one guarded RAG turn and flush Rius observability traces."""
    obs = observability()
    tenant_id, _, subject = _extract_principal(p)
    try:
        with obs.trace_span(
            "rag.chat",
            input_value={"question": question, "tenant_id": tenant_id},
            user_id=subject,
        ) as span:
            r = graph.invoke(
                {"principal": p, "question": question, "history": history or []}
            )
            result = {
                "answer": r.get("answer", ""),
                "sources": r.get("sources", []),
                "status": r.get("status", "answered"),
            }
            span.set_attribute("rag.status", result["status"])
            span.set_attribute("rag.source_count", len(result["sources"]))
            span.set_output({"status": result["status"], "sources": len(result["sources"])})
            return result
    finally:
        obs.flush()
