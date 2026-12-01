"""Runtime HTTP counters, PostgreSQL aggregates, and Prometheus metrics formatting."""

from __future__ import annotations

from collections import defaultdict
import threading
import time
from typing import Any

from app.config import settings
from app.db import connection


class MetricsRecorder:
    """Thread-safe in-process HTTP and RAG runtime counters."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.started_at = time.time()
        self.requests_total = 0
        self.errors_total = 0
        self.latency_ms_sum = 0.0
        self.latency_ms_max = 0.0
        self.routes: dict[str, int] = defaultdict(int)
        self.chat_statuses: dict[str, int] = defaultdict(int)

    def record_request(
        self, route_key: str, status_code: int, elapsed_ms: float
    ) -> None:
        with self._lock:
            self.requests_total += 1
            if status_code >= 500:
                self.errors_total += 1
            self.latency_ms_sum += elapsed_ms
            if elapsed_ms > self.latency_ms_max:
                self.latency_ms_max = elapsed_ms
            self.routes[route_key] += 1

    def record_chat_status(self, chat_status: str) -> None:
        with self._lock:
            self.chat_statuses[chat_status] += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            avg = (
                self.latency_ms_sum / self.requests_total
                if self.requests_total
                else 0.0
            )
            return {
                "uptime_seconds": round(time.time() - self.started_at, 2),
                "requests_total": self.requests_total,
                "errors_total": self.errors_total,
                "avg_latency_ms": round(avg, 2),
                "max_latency_ms": round(self.latency_ms_max, 2),
                "routes": dict(self.routes),
                "chat_statuses": dict(self.chat_statuses),
            }


metrics_recorder = MetricsRecorder()


def collect_db_metrics(tenant_id: str) -> dict[str, Any]:
    """Query tenant-scoped aggregate counts across all Atlas PostgreSQL tables."""
    with connection() as conn:
        doc_rows = conn.execute(
            "SELECT status, COUNT(*)::int AS count FROM documents WHERE tenant_id = %s GROUP BY status",
            (tenant_id,),
        ).fetchall()
        approval_rows = conn.execute(
            "SELECT status, COUNT(*)::int AS count FROM approvals WHERE tenant_id = %s GROUP BY status",
            (tenant_id,),
        ).fetchall()
        msg_row = conn.execute(
            """
            SELECT COUNT(*)::int AS messages_total,
                   COUNT(DISTINCT conversation_id)::int AS conversations_total
            FROM chat_messages
            WHERE tenant_id = %s
            """,
            (tenant_id,),
        ).fetchone()
        fb_row = conn.execute(
            """
            SELECT COUNT(*)::int AS total,
                   COALESCE(SUM(CASE WHEN rating > 0 THEN 1 ELSE 0 END), 0)::int AS positive,
                   COALESCE(SUM(CASE WHEN rating < 0 THEN 1 ELSE 0 END), 0)::int AS negative
            FROM feedback
            WHERE tenant_id = %s
            """,
            (tenant_id,),
        ).fetchone()
        audit_rows = conn.execute(
            "SELECT action, COUNT(*)::int AS count FROM audit_events WHERE tenant_id = %s GROUP BY action",
            (tenant_id,),
        ).fetchall()

    return {
        "documents": {r["status"]: r["count"] for r in doc_rows},
        "approvals": {r["status"]: r["count"] for r in approval_rows},
        "conversations": dict(
            msg_row or {"messages_total": 0, "conversations_total": 0}
        ),
        "feedback": dict(fb_row or {"total": 0, "positive": 0, "negative": 0}),
        "audit_events": {r["action"]: r["count"] for r in audit_rows},
    }


def build_metrics_payload(tenant_id: str) -> dict[str, Any]:
    """Assemble combined runtime, database, and configuration metrics."""
    cfg = settings()
    return {
        "tenant_id": tenant_id,
        "runtime": metrics_recorder.snapshot(),
        "database": collect_db_metrics(tenant_id),
        "config": {
            "service_name": cfg.RIUS_SERVICE_NAME,
            "rius_disabled": cfg.RIUS_DISABLED,
            "llm_model": cfg.GEMINI_MODEL,
            "embedding_model": cfg.GEMINI_EMBEDDING_MODEL,
            "embed_dim": cfg.EMBED_DIM,
            "hitl_enabled": cfg.hitl_enables,
        },
    }


def _prom_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def format_prometheus_metrics(tenant_id: str) -> str:
    """Render runtime and database metrics in Prometheus text exposition format."""
    snap = metrics_recorder.snapshot()
    db_metrics = collect_db_metrics(tenant_id)
    tenant = _prom_label(tenant_id)
    lines = [
        "# TYPE atlas_http_requests_total counter",
        f"atlas_http_requests_total {snap['requests_total']}",
        "# TYPE atlas_http_errors_total counter",
        f"atlas_http_errors_total {snap['errors_total']}",
        "# TYPE atlas_http_request_latency_avg_ms gauge",
        f"atlas_http_request_latency_avg_ms {snap['avg_latency_ms']}",
        "# TYPE atlas_messages_total gauge",
        f'atlas_messages_total{{tenant="{tenant}"}} {db_metrics["conversations"]["messages_total"]}',
        "# TYPE atlas_conversations_total gauge",
        f'atlas_conversations_total{{tenant="{tenant}"}} {db_metrics["conversations"]["conversations_total"]}',
    ]
    for doc_status, count in db_metrics["documents"].items():
        lines.append(
            f'atlas_documents_total{{tenant="{tenant}",status="{_prom_label(str(doc_status))}"}} {count}'
        )
    for app_status, count in db_metrics["approvals"].items():
        lines.append(
            f'atlas_approvals_total{{tenant="{tenant}",status="{_prom_label(str(app_status))}"}} {count}'
        )
    for chat_status, count in snap["chat_statuses"].items():
        lines.append(
            f'atlas_chat_responses_total{{status="{_prom_label(str(chat_status))}"}} {count}'
        )
    return "\n".join(lines) + "\n"
