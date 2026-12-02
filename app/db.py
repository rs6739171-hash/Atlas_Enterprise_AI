"""PostgreSQL connection pooling and audit logging helpers."""

from __future__ import annotations

from contextlib import contextmanager
import json
import threading
from typing import Any

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import settings

_POOL_LOCK = threading.Lock()
_POOL: ConnectionPool | None = None


def get_pool() -> ConnectionPool:
    """Return a lazily initialized, thread-safe psycopg ConnectionPool."""
    global _POOL
    if _POOL is not None:
        return _POOL
    with _POOL_LOCK:
        if _POOL is None:
            url = settings().POSTGRES_DATABASE_URL
            if not url:
                raise RuntimeError("Database URL not found")
            _POOL = ConnectionPool(
                conninfo=url,
                min_size=1,
                max_size=10,
                kwargs={"row_factory": dict_row, "connect_timeout": 10},
                check=ConnectionPool.check_connection,
                open=True,
            )
    return _POOL


def close_pool() -> None:
    """Close the shared connection pool on application shutdown."""
    global _POOL
    with _POOL_LOCK:
        if _POOL is not None:
            _POOL.close()
            _POOL = None


@contextmanager
def connection():
    """Borrow a pooled psycopg connection with dict_row enabled."""
    with get_pool().connection() as conn:
        yield conn


def audit(conn: Any, actor: str, tenant_id: str, action: str, detail: Any) -> None:
    """Insert an audit trail record using an active database connection."""
    conn.execute(
        "INSERT INTO audit_events (actor,tenant_id,action,detail) VALUES (%s,%s,%s,%s)",
        (actor, tenant_id, action, json.dumps(detail)),
    )
