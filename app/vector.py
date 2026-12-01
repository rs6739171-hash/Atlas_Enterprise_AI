"""Pinecone index management, vector upsert, and similarity search."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any

from pinecone import Pinecone, ServerlessSpec
from pinecone.errors import NotFoundError

from app.config import Settings, settings
from app.models import ModelManager, models
from app.observability import RiusObservability, observability


def build_metadata_filter(
    *,
    tenant_id: str | None = None,
    allowed_groups: Sequence[str] | None = None,
    extra_filter: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Build a Pinecone metadata filter combining tenant, ACL groups, and custom rules."""
    merged: dict[str, Any] = dict(extra_filter) if extra_filter else {}
    if tenant_id is not None:
        merged["tenant_id"] = {"$eq": tenant_id}
    if allowed_groups is not None:
        groups = list(allowed_groups)
        if not groups:
            # No groups means no group-restricted document can match.
            merged["allowed_groups"] = {"$in": ["__none__"]}
        else:
            merged["allowed_groups"] = {"$in": groups}
    return merged or None


class VectorStore:
    """Manages Pinecone serverless index creation, vector upserts, and similarity search."""

    def __init__(
        self,
        cfg: Settings | None = None,
        *,
        index_name: str | None = None,
        model_manager: ModelManager | None = None,
        obs: RiusObservability | None = None,
    ) -> None:
        self.cfg = cfg or settings()
        if not self.cfg.PINECONE_API_KEY:
            raise RuntimeError("PINECONE_API_KEY not found")

        self.index_name = index_name or self.cfg.PINECONE_INDEX_NAME
        self._models = model_manager
        self._obs = obs
        self.pc = Pinecone(api_key=self.cfg.PINECONE_API_KEY)
        self._index: Any = None

    def _get_models(self) -> ModelManager:
        if self._models is None:
            self._models = models()
        return self._models

    def _get_obs(self) -> RiusObservability:
        if self._obs is None:
            self._obs = observability()
        return self._obs

    def ensure_index(
        self,*,dimension: int | None = None,metric: str = "cosine",) -> str:
        """Create the Pinecone serverless index if absent and return its host."""
        dim = dimension or self.cfg.EMBED_DIM
        if not self.pc.has_index(self.index_name):
            self.pc.create_index(
                name=self.index_name,
                dimension=dim,
                metric=metric,
                spec=ServerlessSpec(
                    cloud=self.cfg.PINECONE_CLOUD,
                    region=self.cfg.PINECONE_REGION,
                ),
                timeout=self.cfg.PINECONE_READY_TIMEOUT,
            )
        info = self.pc.describe_index(self.index_name)
        if info.dimension is not None and info.dimension != dim:
            raise ValueError(
                f"Pinecone index {self.index_name!r} has dimension {info.dimension}, "
                f"expected {dim}"
            )
        return str(info.host)

    def get_index(self) -> Any:
        """Return a connected Pinecone Index client, creating the index if needed."""
        if self._index is not None:
            return self._index

        configured_host = self.cfg.PINECONE_INDEX_HOST.strip().strip('"').strip("'")
        if (
            self.index_name == self.cfg.PINECONE_INDEX_NAME
            and configured_host.startswith(("https://", "http://")) ):
            host = configured_host
        else:
            host = self.ensure_index()

        self._index = self.pc.Index(host=host)
        return self._index

    def upsert_vectors(self,vectors: Sequence[dict[str, Any]|tuple[str, Sequence[float]]|tuple[str, Sequence[float], Mapping[str, Any]]],*,namespace: str = "",batch_size: int = 100,) -> int:
        """Upsert pre-computed vectors into Pinecone and return the upserted count."""
        if not vectors:
            return 0
        index = self.get_index()
        response = index.upsert(
            vectors=list(vectors),
            namespace=namespace,
            batch_size=batch_size,
            show_progress=False,
        )
        upserted = (
            response.get("upserted_count")
            if isinstance(response, dict)
            else getattr(response, "upserted_count", None)
        )
        return int(upserted if upserted is not None else len(vectors))

    def upsert_texts(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        namespace: str = "",
        batch_size: int = 100,
    ) -> int:
        """Embed text items (`id`, `text`, optional `metadata`) and upsert into Pinecone."""
        if not items:
            return 0
        texts = [str(item["text"]) for item in items]
        embeddings = self._get_models().embed_documents(texts)

        vectors: list[dict[str, Any]] = []
        for item, vector in zip(items, embeddings, strict=True):
            metadata = dict(item.get("metadata") or {})
            metadata.setdefault("text", str(item["text"]))
            vectors.append(
                {
                    "id": str(item["id"]),
                    "values": vector,
                    "metadata": metadata,
                }
            )
        return self.upsert_vectors(
            vectors, namespace=namespace, batch_size=batch_size
        )

    def similarity_search_by_vector(
        self,
        vector: Sequence[float],
        *,
        top_k: int = 5,
        namespace: str = "",
        metadata_filter: Mapping[str, Any] | None = None,
        min_score: float | None = None,
        include_values: bool = False,
    ) -> list[dict[str, Any]]:
        """Run a vector similarity search against Pinecone and return normalized matches."""
        threshold = self.cfg.min_relevance if min_score is None else min_score
        index = self.get_index()

        with self._get_obs().trace_retriever(
            data_source_id=self.index_name,
            top_k=top_k,
            input_value={"namespace": namespace, "filter": dict(metadata_filter or {})},
        ) as span:
            response = index.query(
                vector=list(vector),
                top_k=top_k,
                namespace=namespace,
                filter=dict(metadata_filter) if metadata_filter else None,
                include_values=include_values,
                include_metadata=True,
            )
            raw_matches = (
                response.get("matches", [])
                if isinstance(response, dict)
                else response.matches
            )

            results: list[dict[str, Any]] = []
            for match in raw_matches:
                is_dict = isinstance(match, dict)
                score = float(match["score"] if is_dict else match.score)
                if score < threshold:
                    continue
                item: dict[str, Any] = {
                    "id": match["id"] if is_dict else match.id,
                    "score": score,
                    "metadata": dict(
                        (match.get("metadata") if is_dict else match.metadata) or {}
                    ),
                }
                if include_values:
                    item["values"] = list(
                        (match.get("values") if is_dict else match.values) or []
                    )
                results.append(item)

            span.set_retrieved_documents(
                [{"id": r["id"], "score": r["score"]} for r in results]
            )
            return results

    def similarity_search(
        self,
        query: str,
        *,
        top_k: int = 5,
        namespace: str = "",
        metadata_filter: Mapping[str, Any] | None = None,
        tenant_id: str | None = None,
        allowed_groups: Sequence[str] | None = None,
        min_score: float | None = None,
        include_values: bool = False,
    ) -> list[dict[str, Any]]:
        """Embed a query string and run similarity search in Pinecone."""
        query_vector = self._get_models().embed_query(query)
        combined_filter = build_metadata_filter(
            tenant_id=tenant_id,
            allowed_groups=allowed_groups,
            extra_filter=metadata_filter,
        )
        return self.similarity_search_by_vector(
            query_vector,
            top_k=top_k,
            namespace=namespace,
            metadata_filter=combined_filter,
            min_score=min_score,
            include_values=include_values,
        )

    def delete_vectors(
        self,
        *,
        ids: Sequence[str] | None = None,
        metadata_filter: Mapping[str, Any] | None = None,
        delete_all: bool = False,
        namespace: str = "",
    ) -> None:
        """Delete vectors from Pinecone by IDs, metadata filter, or entire namespace."""
        index = self.get_index()
        try:
            index.delete(
                ids=list(ids) if ids is not None else None,
                filter=dict(metadata_filter) if metadata_filter else None,
                delete_all=delete_all,
                namespace=namespace,
            )
        except NotFoundError:
            return

    def delete_by_prefix(self, prefix: str, *, namespace: str = "") -> int:
        """Delete all vectors whose IDs start with prefix and return the deleted count."""
        index = self.get_index()
        deleted = 0
        try:
            for page in index.list(prefix=prefix, namespace=namespace):
                ids = [item.id for item in page.vectors]
                if ids:
                    index.delete(ids=ids, namespace=namespace)
                    deleted += len(ids)
        except NotFoundError:
            return 0
        return deleted

    def delete_index(self, name: str | None = None) -> None:
        """Delete a Pinecone index if it exists."""
        target = name or self.index_name
        if self.pc.has_index(target):
            self.pc.delete_index(target, timeout=self.cfg.PINECONE_READY_TIMEOUT)
            if target == self.index_name:
                self._index = None


@lru_cache
def vector_store() -> VectorStore:
    """Return a cached VectorStore configured from application settings."""
    return VectorStore()


def ensure_index(*, dimension: int | None = None, metric: str = "cosine") -> str:
    """Ensure the configured Pinecone index exists and return its host."""
    return vector_store().ensure_index(dimension=dimension, metric=metric)


def upsert_vectors(
    vectors: Sequence[
        dict[str, Any]
        | tuple[str, Sequence[float]]
        | tuple[str, Sequence[float], Mapping[str, Any]]
    ],
    *,
    namespace: str = "",
    batch_size: int = 100,
) -> int:
    """Upsert vectors using the default VectorStore."""
    return vector_store().upsert_vectors(
        vectors, namespace=namespace, batch_size=batch_size
    )


def similarity_search(
    query: str,
    *,
    top_k: int = 5,
    namespace: str = "",
    metadata_filter: Mapping[str, Any] | None = None,
    tenant_id: str | None = None,
    allowed_groups: Sequence[str] | None = None,
    min_score: float | None = None,
) -> list[dict[str, Any]]:
    """Run similarity search for a query string using the default VectorStore."""
    return vector_store().similarity_search(
        query,
        top_k=top_k,
        namespace=namespace,
        metadata_filter=metadata_filter,
        tenant_id=tenant_id,
        allowed_groups=allowed_groups,
        min_score=min_score,
    )
