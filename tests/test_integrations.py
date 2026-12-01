"""Live integration smoke tests for Gemini, Pinecone, PostgreSQL, and Rius.

Run with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import logging
import os
import time
import unittest
import uuid
from pathlib import Path

import google.genai as genai
from google.genai import errors as genai_errors, types
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
import psycopg
from psycopg import sql
import rius
from rius.semconv import SpanKind

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

EMBEDDING_MODEL = "gemini-embedding-001"
LLM_FALLBACK_MODELS = ("gemini-3.8-flash", "gemini-3.5-flash-lite")


def _load_env() -> None:
    if ENV_PATH.exists():
        load_dotenv(dotenv_path=ENV_PATH, override=True)


def _require_env(name: str) -> str:
    value = os.getenv(name, "").strip().strip('"').strip("'")
    if not value:
        raise unittest.SkipTest(f"Missing required environment variable: {name}")
    return value


class IntegrationSmokeTests(unittest.TestCase):
    """End-to-end smoke checks for external AI, database, and observability services."""

    @classmethod
    def setUpClass(cls) -> None:
        _load_env()

    def test_gemini_embedding_model(self) -> None:
        """Verify Gemini embedding model generates vectors of EMBED_DIM length."""
        _require_env("GEMINI_API_KEY")
        embed_dim = int(os.getenv("EMBED_DIM", "1024"))

        with genai.Client() as client:
            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents="Atlas Enterprise AI embedding health check.",
                config=types.EmbedContentConfig(output_dimensionality=embed_dim),
            )

        self.assertTrue(response.embeddings, "Expected at least one embedding vector.")
        values = response.embeddings[0].values
        self.assertEqual(len(values), embed_dim)
        self.assertTrue(any(v != 0.0 for v in values), "Embedding vector is all zeros.")

    def test_gemini_llm(self) -> None:
        """Verify Gemini LLM responds to a basic prompt."""
        _require_env("GEMINI_API_KEY")
        configured = os.getenv("GEMINI_LLM_MODEL", "").strip()
        candidates = (configured,) if configured else LLM_FALLBACK_MODELS

        response = None
        last_unavailable: Exception | None = None
        with genai.Client() as client:
            for model_name in candidates:
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents="Reply with exactly the word OK.",
                    )
                    break
                except genai_errors.ServerError as exc:
                    if exc.code == 503:
                        last_unavailable = exc
                        continue
                    raise

        if response is None:
            raise AssertionError(
                f"All Gemini LLM candidates returned 503 UNAVAILABLE: {last_unavailable}"
            )

        text = (response.text or "").strip()
        self.assertTrue(text, "Expected non-empty text response from Gemini LLM.")
        self.assertIn("ok", text.lower())

    def test_pinecone_vector_db_and_cleanup(self) -> None:
        """Verify Pinecone upsert/query and remove all injected test data afterward."""
        _require_env("GEMINI_API_KEY")
        api_key = _require_env("PINECONE_API_KEY")
        embed_dim = int(os.getenv("EMBED_DIM", "1024"))
        cloud = os.getenv("PINECONE_CLOUD", "aws").strip() or "aws"
        region = os.getenv("PINECONE_REGION", "us-east-1").strip() or "us-east-1"
        ready_timeout = int(os.getenv("PINECONE_READY_TIMEOUT", "180"))
        configured_target = os.getenv("PINECONE_INDEX_HOST", "").strip().strip('"').strip("'")

        with genai.Client() as genai_client:
            embed_resp = genai_client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents="Pinecone smoke test document.",
                config=types.EmbedContentConfig(output_dimensionality=embed_dim),
            )
        vector = list(embed_resp.embeddings[0].values)
        self.assertEqual(len(vector), embed_dim)

        pc = Pinecone(api_key=api_key)
        existing = {idx.name: idx for idx in pc.list_indexes()}

        # Reuse an existing configured index if found by name or host; otherwise
        # spin up an isolated temporary index and delete it during cleanup.
        target_name = None
        for name, info in existing.items():
            if configured_target in (name, info.host):
                target_name = name
                break

        created_temp_index = False
        if target_name is None:
            target_name = f"atlas-smoke-test-{uuid.uuid4().hex[:8]}"
            pc.create_index(
                name=target_name,
                dimension=embed_dim,
                metric="cosine",
                spec=ServerlessSpec(cloud=cloud, region=region),
                timeout=ready_timeout,
            )
            created_temp_index = True

        namespace = f"__smoke_test_{uuid.uuid4().hex[:8]}"
        vector_id = f"smoke-{uuid.uuid4().hex}"
        index = pc.Index(host=pc.describe_index(target_name).host)

        try:
            index.upsert(
                vectors=[
                    {
                        "id": vector_id,
                        "values": vector,
                        "metadata": {"source": "smoke_test"},
                    }
                ],
                namespace=namespace,
            )

            matched_ids: list[str] = []
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                res = index.query(
                    vector=vector,
                    top_k=1,
                    namespace=namespace,
                    include_metadata=True,
                )
                matches = res.get("matches", []) if isinstance(res, dict) else res.matches
                matched_ids = [
                    m["id"] if isinstance(m, dict) else m.id for m in matches
                ]
                if vector_id in matched_ids:
                    break
                time.sleep(1.0)

            self.assertIn(
                vector_id,
                matched_ids,
                f"Inserted vector {vector_id} was not returned by Pinecone query.",
            )
        finally:
            try:
                index.delete(ids=[vector_id], namespace=namespace)
            except Exception:
                pass
            try:
                if not created_temp_index:
                    remaining: dict | list = {"stale": True}
                    cleanup_deadline = time.monotonic() + 15.0
                    while time.monotonic() < cleanup_deadline:
                        fetched = index.fetch(ids=[vector_id], namespace=namespace)
                        remaining = (
                            fetched.get("vectors", {})
                            if isinstance(fetched, dict)
                            else fetched.vectors
                        )
                        if len(remaining) == 0:
                            break
                        time.sleep(1.0)
                    self.assertEqual(
                        len(remaining),
                        0,
                        "Injected Pinecone test vector was not deleted.",
                    )
            finally:
                if created_temp_index:
                    pc.delete_index(target_name, timeout=ready_timeout)

    def test_postgres_database_and_cleanup(self) -> None:
        """Verify Postgres read/write and drop the temporary test table afterward."""
        db_url = _require_env("POSTGRES_DATABASE_URL")
        table_name = f"_smoke_test_{uuid.uuid4().hex[:12]}"
        marker = f"smoke-{uuid.uuid4().hex}"

        with psycopg.connect(db_url, connect_timeout=10) as conn:
            try:
                conn.execute(
                    sql.SQL(
                        "CREATE TABLE {} ("
                        "id SERIAL PRIMARY KEY, "
                        "payload TEXT NOT NULL"
                        ")"
                    ).format(sql.Identifier(table_name))
                )
                inserted = conn.execute(
                    sql.SQL("INSERT INTO {} (payload) VALUES (%s) RETURNING id, payload")
                    .format(sql.Identifier(table_name)),
                    (marker,),
                ).fetchone()
                self.assertIsNotNone(inserted)
                row_id, row_payload = inserted
                self.assertEqual(row_payload, marker)

                conn.execute(
                    sql.SQL("DELETE FROM {} WHERE id = %s").format(
                        sql.Identifier(table_name)
                    ),
                    (row_id,),
                )
                remaining = conn.execute(
                    sql.SQL("SELECT COUNT(*) FROM {}").format(
                        sql.Identifier(table_name)
                    )
                ).fetchone()
                self.assertEqual(remaining[0], 0)
            finally:
                conn.rollback()
                conn.execute(
                    sql.SQL("DROP TABLE IF EXISTS {}").format(
                        sql.Identifier(table_name)
                    )
                )
                conn.commit()

            exists = conn.execute(
                "SELECT 1 FROM pg_tables WHERE schemaname = current_schema() AND tablename = %s",
                (table_name,),
            ).fetchone()
            self.assertIsNone(exists, "Temporary Postgres test table was not dropped.")

    def test_rius_observability(self) -> None:
        """Verify GlassFlow Rius initializes, records spans, and flushes cleanly."""
        _require_env("RIUS_API_KEY")

        rius_logger = logging.getLogger("rius")
        records: list[logging.LogRecord] = []

        class _ListHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        handler = _ListHandler(level=logging.WARNING)
        rius_logger.addHandler(handler)
        client = rius.init(heartbeat=False)
        try:
            self.assertFalse(
                client.config.disabled,
                "RIUS_DISABLED is enabled; expected tracing to be active.",
            )
            with rius.start_as_current_span(
                "smoke-test-pipeline", kind=SpanKind.CHAIN
            ) as span:
                span.set_attribute("test.suite", "integrations")
                with rius.start_as_current_generation(
                    "smoke-test-llm",
                    model=LLM_FALLBACK_MODELS[0],
                ) as gen:
                    gen.set_usage(input_tokens=1, output_tokens=1)

            flushed = client.flush(timeout_millis=15_000)
            warnings = [r.getMessage() for r in records]
            self.assertTrue(
                flushed,
                f"Rius failed to flush spans to backend. Warnings: {warnings}",
            )
        finally:
            rius_logger.removeHandler(handler)
            client.shutdown()


if __name__ == "__main__":
    unittest.main(verbosity=2)
