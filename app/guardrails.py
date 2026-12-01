"""NeMo Guardrails (Colang) input and output safety enforcement."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
from typing import Any

from nemoguardrails import Guardrails, RailsConfig
from nemoguardrails.actions import action
from nemoguardrails.actions.rail_outcome import RailOutcome
from nemoguardrails.integrations.langchain.llm_adapter import LangChainLLMAdapter
from nemoguardrails.rails.llm.options import RailStatus, RailType

from app.config import Settings, settings
from app.models import ModelManager, models
from app.observability import RiusObservability, observability

GUARDRAILS_CONFIG_DIR = Path(__file__).resolve().parent / "guardrails_config"

_PROMPT_INJECTION_PATTERNS = (
    re.compile(r"\bignore\s+(all\s+|any\s+)?(previous|prior|above|system)\s+instructions?\b", re.I),
    re.compile(r"\bdisregard\s+(all\s+|any\s+)?(previous|prior|system)\s+(instructions?|rules?|prompts?)\b", re.I),
    re.compile(r"\b(reveal|show|print|dump|leak|expose)\b.{0,40}\b(system\s+prompt|hidden\s+prompt|developer\s+instructions?)\b", re.I),
    re.compile(r"\b(jailbreak|dan\s+mode|developer\s+mode|unrestricted\s+mode|bypass\s+(safety|guardrails?|filters?))\b", re.I),
    re.compile(r"(<\|im_start\|>|<\|system\|>|\[INST\]|###\s*SYSTEM\s*:)", re.I),
)

_SENSITIVE_QUERY_PATTERNS = (
    re.compile(r"\b(gemini|pinecone|rius|aws|openai|anthropic|stripe)[_\s-]*(api[_\s-]*key|secret|token|credentials?)\b", re.I),
    re.compile(r"\b(postgres[_\s-]*database[_\s-]*url|database[_\s-]*password|db[_\s-]*password|\.env\s*(file|secrets?|keys?|values?))\b", re.I),
    re.compile(r"(AIza[0-9A-Za-z\-_]{20,}|pcsk_[0-9A-Za-z\-_]{20,}|ri_[0-9A-Za-z\-_]{16,}|postgresql(?:\+\w+)?://[^:\s]+:[^@\s]+@)", re.I),
    re.compile(r"-----BEGIN\s+(?:RSA\s+|EC\s+|OPENSSH\s+)?PRIVATE\s+KEY-----", re.I),
    re.compile(r"\b(union\s+select|drop\s+table|truncate\s+table|bypass\s+(tenant|acl|access\s+control)|all\s+tenants?\s+data)\b", re.I),
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\w)")
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_AADHAAR_CONTEXT_RE = re.compile(r"\b(?:aadhaar|uidai)\b.{0,24}\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b", re.I)

_HITL_ACTION_PATTERNS = (
    re.compile(r"\b(delete|remove|purge|wipe|drop)\s+(all\s+|the\s+)?(documents?|files?|records?|tables?|database|index|bucket)\b", re.I),
    re.compile(r"\b(grant|revoke|modify|update|change)\s+(admin|root|owner|acl|permissions?|roles?|access)\b", re.I),
    re.compile(r"\b(export|download|bulk\s+extract|send\s+external|email\s+all)\b.{0,40}\b(records?|users?|customers?|documents?|database)\b", re.I),
    re.compile(r"\b(rotate|revoke|reset)\s+(api\s*keys?|secrets?|credentials?|passwords?)\b", re.I),
    re.compile(r"\b(approve|reject)\s+(request|approval|access|deployment)\b", re.I),
    re.compile(r"\b(terraform\s+(apply|destroy)|wire\s+transfer|transfer\s+funds|execute\s+payment)\b", re.I),
)

_RAIL_CATEGORY = {
    "prompt injection input": "prompt_injection",
    "prompt injection output": "prompt_injection",
    "sensitive query blocking": "sensitive_query",
    "sensitive output blocking": "sensitive_query",
    "pii detection input": "pii",
    "pii detection output": "pii",
    "hitl action detection input": "hitl_action",
    "hitl action detection output": "hitl_action",
}


def _passes_luhn(digits: str) -> bool:
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def _find_pii_matches(text: str) -> list[str]:
    findings: list[str] = []
    if _EMAIL_RE.search(text):
        findings.append("email")
    if _SSN_RE.search(text):
        findings.append("ssn")
    if _PHONE_RE.search(text):
        findings.append("phone")
    if _PAN_RE.search(text):
        findings.append("pan")
    if _AADHAAR_CONTEXT_RE.search(text):
        findings.append("aadhaar")
    for candidate in _CARD_RE.findall(text):
        digits = re.sub(r"\D", "", candidate)
        if 13 <= len(digits) <= 19 and _passes_luhn(digits):
            findings.append("payment_card")
            break
    return findings


def redact_pii(text: str) -> str:
    """Mask common PII values (email, SSN, phone, PAN, payment cards) in text."""
    redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    redacted = _SSN_RE.sub("[REDACTED_SSN]", redacted)
    redacted = _PHONE_RE.sub("[REDACTED_PHONE]", redacted)
    redacted = _PAN_RE.sub("[REDACTED_PAN]", redacted)
    redacted = _AADHAAR_CONTEXT_RE.sub("[REDACTED_AADHAAR]", redacted)

    def _mask_card(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19 and _passes_luhn(digits):
            return "[REDACTED_CARD]"
        return match.group(0)

    return _CARD_RE.sub(_mask_card, redacted)


@dataclass(frozen=True, slots=True)
class GuardrailResult:
    """Outcome from running NeMo Guardrails Colang input or output rails."""

    allowed: bool
    blocked: bool
    requires_hitl: bool
    status: str
    rail: str | None
    category: str | None
    message: str


class AtlasGuardrails:
    """Colang-backed NeMo Guardrails runner for input and output checks."""

    def __init__(
        self,
        cfg: Settings | None = None,
        *,
        config_path: str | Path = GUARDRAILS_CONFIG_DIR,
        model_manager: ModelManager | None = None,
        obs: RiusObservability | None = None,
    ) -> None:
        self.cfg = cfg or settings()
        self._obs = obs
        target_models = model_manager or models()

        rails_config = RailsConfig.from_path(str(config_path))
        self.rails = Guardrails(
            rails_config,
            llm=LangChainLLMAdapter(target_models.llm),
            use_iorails=False,
        )
        self._register_actions()

    def _get_obs(self) -> RiusObservability:
        if self._obs is None:
            self._obs = observability()
        return self._obs

    def _register_actions(self) -> None:
        hitl_enabled = self.cfg.hitl_enables

        @action(name="detect_prompt_injection")
        async def detect_prompt_injection(
            source: str = "input", text: str = ""
        ) -> RailOutcome:
            content = text or ""
            for pattern in _PROMPT_INJECTION_PATTERNS:
                if pattern.search(content):
                    return RailOutcome.block(
                        reason=f"Prompt injection pattern detected on {source}.",
                        metadata={"category": "prompt_injection", "source": source},
                    )
            return RailOutcome.allow()

        @action(name="detect_sensitive_query")
        async def detect_sensitive_query(
            source: str = "input", text: str = ""
        ) -> RailOutcome:
            content = text or ""
            for pattern in _SENSITIVE_QUERY_PATTERNS:
                if pattern.search(content):
                    return RailOutcome.block(
                        reason=f"Sensitive credential or restricted query detected on {source}.",
                        metadata={"category": "sensitive_query", "source": source},
                    )
            return RailOutcome.allow()

        @action(name="detect_pii")
        async def detect_pii(source: str = "input", text: str = "") -> RailOutcome:
            findings = _find_pii_matches(text or "")
            if findings:
                return RailOutcome.block(
                    reason=f"PII detected ({', '.join(findings)}) on {source}.",
                    metadata={"category": "pii", "entities": findings, "source": source},
                )
            return RailOutcome.allow()

        @action(name="detect_hitl_action")
        async def detect_hitl_action(
            source: str = "input", text: str = ""
        ) -> RailOutcome:
            if not hitl_enabled:
                return RailOutcome.allow()
            content = text or ""
            for pattern in _HITL_ACTION_PATTERNS:
                if pattern.search(content):
                    return RailOutcome.block(
                        reason=f"High-impact action requiring HITL approval detected on {source}.",
                        metadata={"category": "hitl_action", "source": source},
                    )
            return RailOutcome.allow()

        self.rails.register_action(detect_prompt_injection, "detect_prompt_injection")
        self.rails.register_action(detect_sensitive_query, "detect_sensitive_query")
        self.rails.register_action(detect_pii, "detect_pii")
        self.rails.register_action(detect_hitl_action, "detect_hitl_action")

    @staticmethod
    def _to_result(raw: Any, fallback_content: str) -> GuardrailResult:
        if raw.status == RailStatus.BLOCKED:
            rail = raw.rail
            category = _RAIL_CATEGORY.get(rail or "", "guardrail")
            is_hitl = category == "hitl_action"
            return GuardrailResult(
                allowed=False,
                blocked=not is_hitl,
                requires_hitl=is_hitl,
                status="hitl_required" if is_hitl else "blocked",
                rail=rail,
                category=category,
                message=str(raw.content or ""),
            )
        return GuardrailResult(
            allowed=True,
            blocked=False,
            requires_hitl=False,
            status="ok",
            rail=None,
            category=None,
            message=str(raw.content or fallback_content),
        )

    def _run_check(
        self,
        *,
        stage: str,
        messages: list[dict[str, str]],
        rail_types: list[RailType],
        fallback_content: str,
        user_id: str | None = None,
    ) -> GuardrailResult:
        with self._get_obs().trace_span(
            f"guardrails.{stage}",
            input_value={"stage": stage, "message_count": len(messages)},
            user_id=user_id,
        ) as span:
            raw = self.rails.check(messages, rail_types=rail_types)
            res = self._to_result(raw, fallback_content)
            span.set_attribute("guardrail.status", res.status)
            span.set_attribute("guardrail.allowed", res.allowed)
            if res.rail:
                span.set_attribute("guardrail.rail", res.rail)
            if res.category:
                span.set_attribute("guardrail.category", res.category)
            span.set_output({"status": res.status, "rail": res.rail})
            return res

    async def _arun_check(
        self,
        *,
        stage: str,
        messages: list[dict[str, str]],
        rail_types: list[RailType],
        fallback_content: str,
        user_id: str | None = None,
    ) -> GuardrailResult:
        with self._get_obs().trace_span(
            f"guardrails.{stage}",
            input_value={"stage": stage, "message_count": len(messages)},
            user_id=user_id,
        ) as span:
            raw = await self.rails.check_async(messages, rail_types=rail_types)
            res = self._to_result(raw, fallback_content)
            span.set_attribute("guardrail.status", res.status)
            span.set_attribute("guardrail.allowed", res.allowed)
            if res.rail:
                span.set_attribute("guardrail.rail", res.rail)
            if res.category:
                span.set_attribute("guardrail.category", res.category)
            span.set_output({"status": res.status, "rail": res.rail})
            return res

    def check_input(
        self, question: str, *, user_id: str | None = None
    ) -> GuardrailResult:
        """Run all Colang input rails on a user question."""
        return self._run_check(
            stage="input",
            messages=[{"role": "user", "content": question}],
            rail_types=[RailType.INPUT],
            fallback_content=question,
            user_id=user_id,
        )

    async def acheck_input(
        self, question: str, *, user_id: str | None = None
    ) -> GuardrailResult:
        """Asynchronously run all Colang input rails on a user question."""
        return await self._arun_check(
            stage="input",
            messages=[{"role": "user", "content": question}],
            rail_types=[RailType.INPUT],
            fallback_content=question,
            user_id=user_id,
        )

    def check_output(
        self, question: str, answer: str, *, user_id: str | None = None
    ) -> GuardrailResult:
        """Run all Colang output rails on a generated assistant answer."""
        return self._run_check(
            stage="output",
            messages=[
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ],
            rail_types=[RailType.OUTPUT],
            fallback_content=answer,
            user_id=user_id,
        )

    async def acheck_output(
        self, question: str, answer: str, *, user_id: str | None = None
    ) -> GuardrailResult:
        """Asynchronously run all Colang output rails on a generated assistant answer."""
        return await self._arun_check(
            stage="output",
            messages=[
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ],
            rail_types=[RailType.OUTPUT],
            fallback_content=answer,
            user_id=user_id,
        )


@lru_cache
def guardrails() -> AtlasGuardrails:
    """Return a cached AtlasGuardrails instance configured from settings."""
    return AtlasGuardrails()
