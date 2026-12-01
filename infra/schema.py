"""SQLModel and SQLAlchemy schema definitions and DDL helpers for PostgreSQL."""

from __future__ import annotations

from datetime import datetime
from typing import Any
import uuid

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID as PG_UUID
from sqlmodel import Field, SQLModel, create_engine

from app.config import Settings


def _bigserial_pk_field() -> Any:
    """Create a fresh BIGSERIAL primary key field for each table."""
    return Field(
        default=None,
        sa_column=sa.Column(sa.BigInteger, primary_key=True, autoincrement=True),
    )


def _created_at_field() -> Any:
    """Create a fresh timestamptz NOT NULL DEFAULT now() field for each table."""
    return Field(
        default=None,
        sa_column=sa.Column(
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )


class Document(SQLModel, table=True):
    """Ingested document metadata and group-based ACL status."""

    __tablename__ = "documents"
    __table_args__ = (
        sa.CheckConstraint(
            "status IN ('pending', 'processing', 'ready', 'failed', 'retired')",
            name="documents_status_check",
        ),
        sa.Index("documents_acl_idx", "tenant_id", "status"),
    )

    id: uuid.UUID = Field(
        default_factory=uuid.uuid4,
        sa_column=sa.Column(PG_UUID(as_uuid=True), primary_key=True),
    )
    tenant_id: str = Field(sa_type=sa.Text)
    title: str = Field(sa_type=sa.Text)
    owner_sub: str = Field(sa_type=sa.Text)
    allowed_groups: list[str] = Field(
        sa_column=sa.Column(ARRAY(sa.Text), nullable=False)
    )
    s3_key: str = Field(sa_type=sa.Text, unique=True)
    status: str = Field(sa_type=sa.Text)
    current_version: int = Field(
        default=1,
        sa_column=sa.Column(
            sa.Integer, nullable=False, server_default=sa.text("1")
        ),
    )
    created_at: datetime | None = _created_at_field()


class Feedback(SQLModel, table=True):
    """User rating and feedback notes per tenant."""

    __tablename__ = "feedback"
    __table_args__ = (
        sa.CheckConstraint(
            "rating BETWEEN -1 AND 1",
            name="feedback_rating_check",
        ),
    )

    id: int | None = _bigserial_pk_field()
    tenant_id: str = Field(sa_type=sa.Text)
    actor: str = Field(sa_type=sa.Text)
    rating: int = Field(sa_type=sa.Integer, ge=-1, le=1)
    note: str = Field(sa_type=sa.Text)
    created_at: datetime | None = _created_at_field()


class AuditEvent(SQLModel, table=True):
    """Tenant-scoped audit trail events."""

    __tablename__ = "audit_events"
    __table_args__ = (
        sa.Index("audit_tenant_time", "tenant_id", sa.desc("created_at")),
    )

    id: int | None = _bigserial_pk_field()
    actor: str = Field(sa_type=sa.Text)
    tenant_id: str = Field(sa_type=sa.Text)
    action: str = Field(sa_type=sa.Text)
    detail: dict[str, Any] = Field(sa_column=sa.Column(JSONB, nullable=False))
    created_at: datetime | None = _created_at_field()


class Approval(SQLModel, table=True):
    """Human-in-the-loop approval requests."""

    __tablename__ = "approvals"
    __table_args__ = (
        sa.Index("approvals_tenant_idx", "tenant_id", "status"),
    )

    id: uuid.UUID = Field(
        default_factory=uuid.uuid4,
        sa_column=sa.Column(
            PG_UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
    )
    tenant_id: str = Field(sa_type=sa.Text)
    requester: str = Field(sa_type=sa.Text)
    question: str = Field(sa_type=sa.Text)
    status: str = Field(
        default="pending",
        sa_column=sa.Column(
            sa.Text, nullable=False, server_default=sa.text("'pending'")
        ),
    )
    reviewer: str | None = Field(default=None, sa_type=sa.Text, nullable=True)
    created_at: datetime | None = _created_at_field()
    reviewed_at: datetime | None = Field(
        default=None,
        sa_column=sa.Column(sa.DateTime(timezone=True), nullable=True),
    )


class ChatMessage(SQLModel, table=True):
    """Persistent short-term conversation memory (Aurora, no local database)."""

    __tablename__ = "chat_messages"
    __table_args__ = (
        sa.CheckConstraint(
            "role IN ('user', 'assistant')",
            name="chat_messages_role_check",
        ),
        sa.Index(
            "chat_messages_session_idx",
            "tenant_id",
            "conversation_id",
            sa.desc("id"),
        ),
    )

    id: int | None = _bigserial_pk_field()
    tenant_id: str = Field(sa_type=sa.Text)
    conversation_id: uuid.UUID = Field(sa_type=PG_UUID(as_uuid=True))
    role: str = Field(sa_type=sa.Text)
    content: str = Field(sa_type=sa.Text)
    created_at: datetime | None = _created_at_field()


def normalize_postgres_url(url: str) -> str:
    """Ensure SQLAlchemy uses the installed psycopg v3 driver."""
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://") :]
    return url


def get_engine(database_url: str | None = None, *, echo: bool = False) -> sa.Engine:
    """Build a SQLAlchemy engine from an explicit URL or Settings."""
    raw_url = database_url or Settings().POSTGRES_DATABASE_URL
    return create_engine(normalize_postgres_url(raw_url), echo=echo, pool_pre_ping=True)


def create_schema(engine: sa.Engine | None = None) -> None:
    """Create all tables and indexes if they do not already exist."""
    target = engine or get_engine()
    try:
        SQLModel.metadata.create_all(target, checkfirst=True)
    finally:
        if engine is None:
            target.dispose()


def drop_schema(engine: sa.Engine | None = None) -> None:
    """Drop all schema tables and indexes if they exist."""
    target = engine or get_engine()
    try:
        SQLModel.metadata.drop_all(target, checkfirst=True)
    finally:
        if engine is None:
            target.dispose()


if __name__ == "__main__":
    create_schema()
