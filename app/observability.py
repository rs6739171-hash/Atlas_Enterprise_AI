"""GlassFlow Rius observability wrapper and LangChain callback handler."""
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from functools import lru_cache
import threading
from typing import Any
import uuid

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGeneration, LLMResult
import rius
from rius import Generation, Observation, client as rius_client
from rius.semconv import (
    EMBEDDING_MODEL_NAME,
    GEN_AI_PROVIDER_NAME,
    GEN_AI_REQUEST_MODEL,
    SpanKind,
)

from app.config import Settings, settings

_ROLE_MAP = {
    "human": "user",
    "ai": "assistant",
    "system": "system",
    "tool": "tool",
}


def _extract_text(content: Any) -> str:
    """Normalize LangChain string or block-list message content into plain text."""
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


def _format_messages(messages: Sequence[Sequence[BaseMessage]]) -> list[dict[str, str]]:
    formatted: list[dict[str, str]] = []
    for batch in messages:
        for msg in batch:
            role = _ROLE_MAP.get(msg.type, msg.type)
            formatted.append({"role": role, "content": _extract_text(msg.content)})
    return formatted


class RiusLangChainCallback(BaseCallbackHandler):
    """Traces LangChain LLM / chat model invocations into GlassFlow Rius."""

    def __init__(self, default_model: str | None = None) -> None:
        super().__init__()
        self._default_model = default_model
        self._lock = threading.Lock()
        self._generations: dict[uuid.UUID, Generation] = {}

    def _resolve_model(
        self,
        serialized: dict[str, Any] | None,
        invocation_params: dict[str, Any] | None,
        metadata: dict[str, Any] | None,
    ) -> str | None:
        for source in (invocation_params, metadata):
            if isinstance(source, dict):
                model = source.get("model") or source.get("model_name") or source.get("ls_model_name")
                if isinstance(model, str) and model:
                    return model
        if isinstance(serialized, dict):
            kwargs = serialized.get("kwargs")
            if isinstance(kwargs, dict):
                model = kwargs.get("model") or kwargs.get("model_name")
                if isinstance(model, str) and model:
                    return model
        return self._default_model

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: uuid.UUID,
        invocation_params: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        model_name = self._resolve_model(serialized, invocation_params, metadata)
        gen = rius.start_generation(
            model=model_name,
            provider="google",
            input=_format_messages(messages),
            operation="chat",
        )
        with self._lock:
            self._generations[run_id] = gen

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: uuid.UUID,
        invocation_params: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        model_name = self._resolve_model(serialized, invocation_params, metadata)
        gen = rius.start_generation(
            model=model_name,
            provider="google",
            input="\n".join(prompts),
            operation="text_completion",
        )
        with self._lock:
            self._generations[run_id] = gen

    def on_llm_new_token(
        self,
        token: str,
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        with self._lock:
            gen = self._generations.get(run_id)
        if gen is not None:
            gen.record_first_token()

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        with self._lock:
            gen = self._generations.pop(run_id, None)
        if gen is None:
            return
        try:
            if response.generations and response.generations[0]:
                first = response.generations[0][0]
                if isinstance(first, ChatGeneration):
                    msg = first.message
                    gen.set_output(_extract_text(msg.content))
                    usage = getattr(msg, "usage_metadata", None)
                    if isinstance(usage, dict):
                        gen.set_usage(
                            input_tokens=usage.get("input_tokens"),
                            output_tokens=usage.get("output_tokens"),
                        )
                    resp_meta = getattr(msg, "response_metadata", None)
                    if isinstance(resp_meta, dict):
                        resp_model = resp_meta.get("model_name") or resp_meta.get("model")
                        if isinstance(resp_model, str) and resp_model:
                            gen.set_response_model(resp_model)
                        finish = resp_meta.get("finish_reason")
                        if isinstance(finish, str) and finish:
                            gen.set_finish_reasons(finish)
                else:
                    gen.set_output(first.text)
        finally:
            gen.end()

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        with self._lock:
            gen = self._generations.pop(run_id, None)
        if gen is None:
            return
        try:
            gen.record_exception(error)
        finally:
            gen.end()


class RiusObservability:
    """Initializes GlassFlow Rius from Settings and traces embedding and LLM calls."""

    def __init__(
        self,
        cfg: Settings | None = None,
        *,
        heartbeat: bool = False,
    ) -> None:
        self.cfg = cfg or settings()
        self.disabled = self.cfg.RIUS_DISABLED
        if not self.disabled and not self.cfg.RIUS_API_KEY:
            raise RuntimeError("RIUS_API_KEY not found")

        existing = rius_client._current_client
        if existing is not None and not existing._is_shutdown:
            self.client = existing
        else:
            self.client = rius.init(
                api_key=self.cfg.RIUS_API_KEY,
                service_name=self.cfg.RIUS_SERVICE_NAME,
                disabled=self.cfg.RIUS_DISABLED,
                capture_content=self.cfg.RIUS_CAPTURE_CONTENT,
                heartbeat=heartbeat,
            )
        self._langchain_handler = RiusLangChainCallback(
            default_model=self.cfg.GEMINI_MODEL
        )

    @property
    def callbacks(self) -> list[BaseCallbackHandler]:
        """Return LangChain callbacks when Rius tracing is enabled."""
        return [] if self.disabled else [self._langchain_handler]

    @contextmanager
    def trace_embedding(
        self,
        *,
        model: str,
        operation: str,
        input_value: Any,
        dimensions: int | None = None,
    ) -> Iterator[Observation]:
        """Trace an embedding call as an EMBEDDING span."""
        with rius.start_as_current_span(
            f"embeddings {model}",
            kind=SpanKind.EMBEDDING,
            input=input_value,
        ) as span:
            span.set_attribute(GEN_AI_PROVIDER_NAME, "google")
            span.set_attribute(GEN_AI_REQUEST_MODEL, model)
            span.set_attribute(EMBEDDING_MODEL_NAME, model)
            span.set_attribute("embedding.operation", operation)
            if dimensions is not None:
                span.set_attribute("embedding.requested_dimensions", dimensions)
            yield span

    @contextmanager
    def trace_generation(
        self,
        *,
        model: str | None = None,
        input_value: Any = None,
        operation: str = "chat",
    ) -> Iterator[Generation]:
        """Trace an explicit LLM generation call outside LangChain callbacks."""
        with rius.start_as_current_generation(
            model=model or self.cfg.GEMINI_MODEL,
            provider="google",
            input=input_value,
            operation=operation,
        ) as gen:
            yield gen

    @contextmanager
    def trace_retriever(
        self,
        *,
        data_source_id: str,
        top_k: int,
        input_value: Any = None,
    ) -> Iterator[Observation]:
        """Trace a vector database similarity search as a RETRIEVER span."""
        with rius.start_as_current_span(
            f"retrieval {data_source_id}",
            kind=SpanKind.RETRIEVER,
            input=input_value,
            data_source_id=data_source_id,
            top_k=top_k,
        ) as span:
            yield span

    @contextmanager
    def trace_span(
        self,
        name: str,
        *,
        kind: SpanKind = SpanKind.CHAIN,
        input_value: Any = None,
        user_id: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[Observation]:
        """Trace a pipeline stage or worker operation as a Rius span."""
        with rius.start_as_current_span(
            name,
            kind=kind,
            input=input_value,
            user_id=user_id,
        ) as span:
            for key, value in (attributes or {}).items():
                if value is not None:
                    span.set_attribute(key, value)
            yield span

    def flush(self, timeout_millis: int = 15_000) -> bool:
        """Flush buffered Rius spans and report whether export succeeded."""
        return self.client.flush(timeout_millis=timeout_millis)

    def shutdown(self) -> None:
        """Flush and shut down the Rius client."""
        self.client.shutdown()


@lru_cache
def observability() -> RiusObservability:
    """Return a cached RiusObservability instance configured from settings."""
    return RiusObservability()
