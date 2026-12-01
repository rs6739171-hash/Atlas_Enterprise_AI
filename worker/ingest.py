"""Document ingestion worker: extract text, chunk, embed, upsert to Pinecone, and update Postgres."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docx import Document as DocxDocument
from pypdf import PdfReader

from app.db import audit, connection
from app.models import ModelManager, models
from app.observability import RiusObservability, observability
from app.vector import VectorStore, vector_store

CHUNK_SIZE = 1200
OVERLAP = 180
DOWNLOAD_DIR = ROOT / "worker" / "downloads"
FALLBACK_DOCS_DIR = ROOT / "ATLAS_DOCS"


def extract_text(file_path: str | Path) -> str:
    """Extract plain text from a PDF, DOCX, or UTF-8 text file."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Document file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = [
            (page.extract_text() or "").strip()
            for page in reader.pages
        ]
        text = "\n\n".join(p for p in pages if p)
    elif suffix == ".docx":
        doc = DocxDocument(str(path))
        parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        text = "\n\n".join(parts)
    elif suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
    else:
        raise ValueError(f"Unsupported document extension: {path.suffix!r}")

    if not text.strip():
        raise ValueError(f"No extractable text found in {path.name}")
    return text


def chunk_text(
    text: str,
    *,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
) -> list[str]:
    """Split text into overlapping chunks without breaking words where possible."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    length = len(cleaned)
    min_snap = int(chunk_size * 0.6)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            window = cleaned[start:end]
            for sep in ("\n\n", "\n", ". ", " "):
                pos = window.rfind(sep)
                if pos >= min_snap:
                    end = start + pos + (1 if sep == ". " else 0)
                    break

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= length:
            break
        start = max(end - overlap, start + 1)

    return chunks


def resolve_document_path(s3_key: str, file_path: str | Path | None = None) -> Path:
    """Resolve a local path from explicit override, worker/downloads, or ATLAS_DOCS."""
    if file_path is not None:
        resolved = Path(file_path)
        if resolved.is_file():
            return resolved
        raise FileNotFoundError(f"Document file not found: {resolved}")

    for base_dir in (DOWNLOAD_DIR, FALLBACK_DOCS_DIR):
        candidate = base_dir / s3_key
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find {s3_key!r} in {DOWNLOAD_DIR} or {FALLBACK_DOCS_DIR}"
    )


def _set_document_status(conn, document_id: str | uuid.UUID, status: str) -> None:
    conn.execute(
        "UPDATE documents SET status = %s WHERE id = %s",
        (status, str(document_id)),
    )


def _fetch_document(conn, document_id: str | uuid.UUID) -> dict:
    row = conn.execute(
        """
        SELECT id, tenant_id, title, owner_sub, allowed_groups, s3_key, status, current_version
        FROM documents
        WHERE id = %s
        """,
        (str(document_id),),
    ).fetchone()
    if row is None:
        raise LookupError(f"Document {document_id} not found in PostgreSQL")
    return dict(row)


def ingest_document(
    document_id: str | uuid.UUID,
    *,
    file_path: str | Path | None = None,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
    namespace: str = "",
    store: VectorStore | None = None,
    model_manager: ModelManager | None = None,
    obs: RiusObservability | None = None,
) -> dict[str, object]:
    """Ingest one document from local storage into Pinecone and update Postgres status."""
    target_obs = obs or observability()
    target_models = model_manager or (
        models() if obs is None else ModelManager(obs=target_obs)
    )
    target_store = store or VectorStore(model_manager=target_models, obs=target_obs)

    try:
        with target_obs.trace_span(
            "ingest_document",
            input_value={
                "document_id": str(document_id),
                "chunk_size": chunk_size,
                "overlap": overlap,
                "namespace": namespace,
            },
        ) as root_span:
            with connection() as conn:
                doc = _fetch_document(conn, document_id)
                _set_document_status(conn, doc["id"], "processing")
                conn.commit()

            doc_id_str = str(doc["id"])
            version = int(doc["current_version"])
            root_span.set_attribute("document.id", doc_id_str)
            root_span.set_attribute("tenant.id", doc["tenant_id"])
            root_span.set_attribute("document.s3_key", doc["s3_key"])
            root_span.set_attribute("document.version", version)
            root_span.set_attribute("user.id", doc["owner_sub"])

            try:
                with target_obs.trace_span(
                    "ingest.extract_text",
                    input_value={"s3_key": doc["s3_key"]},
                ) as extract_span:
                    local_path = resolve_document_path(
                        doc["s3_key"], file_path=file_path
                    )
                    extract_span.set_attribute(
                        "file.extension", local_path.suffix.lower()
                    )
                    raw_text = extract_text(local_path)
                    extract_span.set_attribute("text.chars", len(raw_text))
                    extract_span.set_output({"chars": len(raw_text)})

                with target_obs.trace_span(
                    "ingest.chunk_text",
                    input_value={
                        "chars": len(raw_text),
                        "chunk_size": chunk_size,
                        "overlap": overlap,
                    },
                ) as chunk_span:
                    chunks = chunk_text(
                        raw_text, chunk_size=chunk_size, overlap=overlap
                    )
                    if not chunks:
                        raise ValueError(f"No chunks produced for document {doc['id']}")
                    chunk_span.set_attribute("chunk.count", len(chunks))
                    chunk_span.set_output({"chunks": len(chunks)})

                embeddings = target_models.embed_documents(chunks)

                vectors = [
                    {
                        "id": f"{doc_id_str}:v{version}:{idx}",
                        "values": vec,
                        "metadata": {
                            "document_id": doc_id_str,
                            "tenant_id": doc["tenant_id"],
                            "title": doc["title"],
                            "s3_key": doc["s3_key"],
                            "allowed_groups": list(doc["allowed_groups"]),
                            "version": version,
                            "chunk_index": idx,
                            "text": chunk,
                        },
                    }
                    for idx, (chunk, vec) in enumerate(
                        zip(chunks, embeddings, strict=True)
                    )
                ]

                with target_obs.trace_span(
                    "ingest.pinecone_upsert",
                    input_value={
                        "index": target_store.index_name,
                        "namespace": namespace,
                        "vectors": len(vectors),
                    },
                ) as upsert_span:
                    # Ensure index exists and remove any stale vectors for this document ID.
                    target_store.get_index()
                    deleted_count = target_store.delete_by_prefix(
                        f"{doc_id_str}:", namespace=namespace
                    )
                    upserted_count = target_store.upsert_vectors(
                        vectors, namespace=namespace
                    )
                    upsert_span.set_attribute(
                        "pinecone.index", target_store.index_name
                    )
                    upsert_span.set_attribute("pinecone.deleted_vectors", deleted_count)
                    upsert_span.set_attribute(
                        "pinecone.upserted_vectors", upserted_count
                    )
                    upsert_span.set_output(
                        {"deleted": deleted_count, "upserted": upserted_count}
                    )

                with connection() as conn:
                    _set_document_status(conn, doc["id"], "ready")
                    audit(
                        conn,
                        doc["owner_sub"],
                        doc["tenant_id"],
                        "document_ingested",
                        {
                            "document_id": doc_id_str,
                            "s3_key": doc["s3_key"],
                            "version": version,
                            "chunks": len(chunks),
                            "upserted": upserted_count,
                        },
                    )
                    conn.commit()

                result: dict[str, object] = {
                    "document_id": doc_id_str,
                    "status": "ready",
                    "chunks": len(chunks),
                    "upserted": upserted_count,
                }
                root_span.set_output(result)
                return result
            except Exception as exc:
                with connection() as conn:
                    _set_document_status(conn, doc["id"], "failed")
                    audit(
                        conn,
                        doc["owner_sub"],
                        doc["tenant_id"],
                        "document_ingest_failed",
                        {
                            "document_id": doc_id_str,
                            "s3_key": doc["s3_key"],
                            "error": f"{type(exc).__name__}: {exc}",
                        },
                    )
                    conn.commit()
                raise
    finally:
        target_obs.flush()


def ingest_pending(
    *,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
    namespace: str = "",
    store: VectorStore | None = None,
    model_manager: ModelManager | None = None,
    obs: RiusObservability | None = None,
) -> list[dict[str, object]]:
    """Process all documents currently marked 'pending' in PostgreSQL."""
    target_obs = obs or observability()
    with connection() as conn:
        rows = conn.execute(
            "SELECT id FROM documents WHERE status = 'pending' ORDER BY created_at ASC"
        ).fetchall()

    results: list[dict[str, object]] = []
    try:
        with target_obs.trace_span(
            "ingest_pending",
            input_value={"pending_count": len(rows), "namespace": namespace},
        ) as batch_span:
            for row in rows:
                doc_id = row["id"]
                try:
                    results.append(
                        ingest_document(
                            doc_id,
                            chunk_size=chunk_size,
                            overlap=overlap,
                            namespace=namespace,
                            store=store,
                            model_manager=model_manager,
                            obs=target_obs,
                        )
                    )
                except Exception as exc:
                    results.append(
                        {
                            "document_id": str(doc_id),
                            "status": "failed",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
            batch_span.set_attribute("ingest.total_processed", len(results))
            batch_span.set_output({"processed": len(results)})
            return results
    finally:
        target_obs.flush()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest Atlas documents into Pinecone.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--document-id", help="UUID of a single document row to ingest.")
    group.add_argument(
        "--pending",
        action="store_true",
        help="Ingest all documents with status='pending' in PostgreSQL.",
    )
    parser.add_argument(
        "--file",
        dest="file_path",
        default=None,
        help="Optional local file path override for --document-id.",
    )
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=OVERLAP)
    parser.add_argument("--namespace", default="")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        if args.pending:
            results = ingest_pending(
                chunk_size=args.chunk_size,
                overlap=args.overlap,
                namespace=args.namespace,
            )
            print(f"Processed {len(results)} pending document(s): {results}")
            return 1 if any(r.get("status") == "failed" for r in results) else 0

        result = ingest_document(
            args.document_id,
            file_path=args.file_path,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            namespace=args.namespace,
        )
        print(result)
        return 0
    finally:
        observability().shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
