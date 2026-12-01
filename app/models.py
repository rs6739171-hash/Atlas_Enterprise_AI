"""Gemini LLM and embedding model initialization with Rius tracing."""

from __future__ import annotations

from functools import lru_cache

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)

from app.config import Settings, settings
from app.observability import RiusObservability, observability


class ModelManager:
    """Initializes and exposes traced Gemini chat LLM and embedding models."""

    def __init__(
        self,
        cfg: Settings | None = None,
        *,
        temperature: float | None = None,
        obs: RiusObservability | None = None,
    ) -> None:
        self.cfg = cfg or settings()
        if not self.cfg.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY not found")

        self.obs = obs or observability()
        self.llm = self._build_llm(temperature=temperature)
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=self.cfg.GEMINI_EMBEDDING_MODEL,
            api_key=self.cfg.GEMINI_API_KEY,
            output_dimensionality=self.cfg.EMBED_DIM,
        )

    def _build_llm(
        self, *, temperature: float | None = None
    ) -> ChatGoogleGenerativeAI:
        kwargs: dict[str, object] = {
            "model": self.cfg.GEMINI_MODEL,
            "api_key": self.cfg.GEMINI_API_KEY,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if self.obs.callbacks:
            kwargs["callbacks"] = self.obs.callbacks
        return ChatGoogleGenerativeAI(**kwargs)

    def get_llm(
        self, *, temperature: float | None = None
    ) -> ChatGoogleGenerativeAI:
        """Return the initialized LLM, or a variant with a custom temperature."""
        if temperature is None or temperature == self.llm.temperature:
            return self.llm
        return self._build_llm(temperature=temperature)

    def embed_query(self, text: str) -> list[float]:
        """Generate and trace an embedding vector for a retrieval query."""
        with self.obs.trace_embedding(
            model=self.cfg.GEMINI_EMBEDDING_MODEL,
            operation="embed_query",
            input_value=text,
            dimensions=self.cfg.EMBED_DIM,
        ) as span:
            vector = self.embeddings.embed_query(
                text,
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=self.cfg.EMBED_DIM,
            )
            span.set_attribute("embedding.vector_count", 1)
            span.set_attribute("embedding.actual_dimensions", len(vector))
            span.set_output({"count": 1, "dimensions": len(vector)})
            return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate and trace embedding vectors for document chunks."""
        with self.obs.trace_embedding(
            model=self.cfg.GEMINI_EMBEDDING_MODEL,
            operation="embed_documents",
            input_value={"count": len(texts), "texts": texts},
            dimensions=self.cfg.EMBED_DIM,
        ) as span:
            vectors = self.embeddings.embed_documents(
                texts,
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=self.cfg.EMBED_DIM,
            )
            dim = len(vectors[0]) if vectors else 0
            span.set_attribute("embedding.vector_count", len(vectors))
            span.set_attribute("embedding.actual_dimensions", dim)
            span.set_output({"count": len(vectors), "dimensions": dim})
            return vectors


@lru_cache
def models() -> ModelManager:
    """Return a cached ModelManager configured from application settings."""
    return ModelManager()
