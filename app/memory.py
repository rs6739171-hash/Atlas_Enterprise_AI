"""PostgreSQL-backed short-term conversation memory for Atlas Enterprise AI."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any
import uuid

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from app.config import Settings, settings
from app.db import connection
from app.observability import RiusObservability, observability

_VALID_ROLES = frozenset({"user", "assistant"})
_ROLE_ALIASES = {
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "ai": "assistant",
}

_INSERT_MESSAGE_SQL = """
INSERT INTO chat_messages (tenant_id, conversation_id, role, content)
VALUES (%s, %s, %s, %s)
RETURNING id, tenant_id, conversation_id, role, content, created_at
"""

_SELECT_HISTORY_SQL = """
SELECT id, tenant_id, conversation_id, role, content, created_at
FROM chat_messages
WHERE tenant_id = %s AND conversation_id = %s
ORDER BY id DESC
LIMIT %s
"""

_LIST_CONVERSATIONS_SQL = """
SELECT DISTINCT ON (conversation_id)
    id AS last_id,
    conversation_id,
    role AS last_role,
    content AS last_content,
    created_at AS last_message_at,
    COUNT(*) OVER (PARTITION BY tenant_id, conversation_id) AS message_count
FROM chat_messages
WHERE tenant_id = %s
ORDER BY conversation_id, id DESC
"""

_LIST_CONVERSATIONS_RANKED_SQL = f"""
SELECT conversation_id, last_role, last_content, last_message_at, message_count
FROM ({_LIST_CONVERSATIONS_SQL}) AS latest
ORDER BY last_message_at DESC, last_id DESC
LIMIT %s
"""

_DELETE_CONVERSATION_SQL = """
DELETE FROM chat_messages
WHERE tenant_id = %s AND conversation_id = %s
"""


def new_conversation_id() -> uuid.UUID:
    """Generate a new UUID for a conversation session."""
    return uuid.uuid4()


def _normalize_tenant_id(tenant_id: str) -> str:
    cleaned = tenant_id.strip() if isinstance(tenant_id, str) else ""
    if not cleaned:
        raise ValueError("tenant_id must be a non-empty string.")
    return cleaned


def _normalize_conversation_id(conversation_id: uuid.UUID | str) -> uuid.UUID:
    if isinstance(conversation_id, uuid.UUID):
        return conversation_id
    if isinstance(conversation_id, str):
        try:
            return uuid.UUID(conversation_id.strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid conversation_id {conversation_id!r}: expected UUID."
            ) from exc
    raise ValueError(f"Invalid conversation_id type: {type(conversation_id).__name__}")


def _normalize_role(role: str) -> str:
    key = role.strip().lower() if isinstance(role, str) else ""
    normalized = _ROLE_ALIASES.get(key)
    if normalized not in _VALID_ROLES:
        raise ValueError(f"Invalid message role {role!r}: expected 'user' or 'assistant'.")
    return normalized


def _normalize_content(content: Any) -> str:
    if not isinstance(content, str):
        raise TypeError(f"Message content must be str, got {type(content).__name__}.")
    if not content.strip():
        raise ValueError("Message content must not be empty.")
    return content


def _coerce_message_item(
    item: tuple[str, str] | Mapping[str, Any] | BaseMessage,
) -> tuple[str, str]:
    if isinstance(item, BaseMessage):
        text = getattr(item, "text", None) or str(item.content)
        return _normalize_role(item.type), _normalize_content(text)
    if isinstance(item, Mapping):
        return _normalize_role(str(item.get("role", ""))), _normalize_content(
            item.get("content")
        )
    if isinstance(item, tuple) and len(item) == 2:
        return _normalize_role(item[0]), _normalize_content(item[1])
    raise TypeError(
        f"Unsupported message item {type(item).__name__}: expected BaseMessage, dict, or (role, content)."
    )


class ConversationMemory:
    """Persists and retrieves tenant-scoped chat history in PostgreSQL (chat_messages)."""

    def __init__(
        self,
        cfg: Settings | None = None,
        *,
        obs: RiusObservability | None = None,
    ) -> None:
        self.cfg = cfg or settings()
        self._obs = obs

    def _get_obs(self) -> RiusObservability:
        if self._obs is None:
            self._obs = observability()
        return self._obs

    def append_messages(
        self,
        tenant_id: str,
        conversation_id: uuid.UUID | str,
        messages: Sequence[tuple[str, str] | Mapping[str, Any] | BaseMessage],
    ) -> list[dict[str, Any]]:
        """Atomically persist one or more messages for a conversation in PostgreSQL."""
        tenant = _normalize_tenant_id(tenant_id)
        conv_id = _normalize_conversation_id(conversation_id)
        normalized = [_coerce_message_item(item) for item in messages]
        if not normalized:
            return []

        with self._get_obs().trace_span(
            "memory.save_messages",
            input_value={
                "tenant_id": tenant,
                "conversation_id": str(conv_id),
                "message_count": len(normalized),
            },
        ) as span:
            inserted: list[dict[str, Any]] = []
            with connection() as conn:
                for role, content in normalized:
                    row = conn.execute(
                        _INSERT_MESSAGE_SQL,
                        (tenant, conv_id, role, content),
                    ).fetchone()
                    if row is None:
                        raise RuntimeError("PostgreSQL did not return inserted chat message.")
                    inserted.append(dict(row))
                conn.commit()
            span.set_attribute("memory.inserted_count", len(inserted))
            span.set_output({"inserted": len(inserted)})
            return inserted

    def append_message(
        self,
        tenant_id: str,
        conversation_id: uuid.UUID | str,
        role: str,
        content: str,
    ) -> dict[str, Any]:
        """Persist a single user or assistant message in PostgreSQL."""
        return self.append_messages(tenant_id, conversation_id, [(role, content)])[0]

    def save_turn(
        self,
        tenant_id: str,
        conversation_id: uuid.UUID | str,
        question: str,
        answer: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Atomically persist a user question and assistant answer for a conversation turn."""
        rows = self.append_messages(
            tenant_id,
            conversation_id,
            [("user", question), ("assistant", answer)],
        )
        return rows[0], rows[1]

    def get_history(
        self,
        tenant_id: str,
        conversation_id: uuid.UUID | str,
        *,
        turns: int | None = None,
        include_metadata: bool = False,
    ) -> list[dict[str, Any]]:
        """Retrieve up to the last `turns` conversation turns in chronological order."""
        tenant = _normalize_tenant_id(tenant_id)
        conv_id = _normalize_conversation_id(conversation_id)
        turn_limit = self.cfg.memory_turns if turns is None else int(turns)
        if turn_limit <= 0:
            return []

        max_messages = turn_limit * 2
        with self._get_obs().trace_span(
            "memory.get_history",
            input_value={
                "tenant_id": tenant,
                "conversation_id": str(conv_id),
                "turns": turn_limit,
            },
        ) as span:
            with connection() as conn:
                rows = conn.execute(
                    _SELECT_HISTORY_SQL,
                    (tenant, conv_id, max_messages),
                ).fetchall()

            ordered = [dict(row) for row in reversed(rows)]
            span.set_attribute("memory.message_count", len(ordered))
            span.set_output({"messages": len(ordered)})
            if include_metadata:
                return ordered
            return [{"role": row["role"], "content": row["content"]} for row in ordered]

    def get_langchain_history(
        self,
        tenant_id: str,
        conversation_id: uuid.UUID | str,
        *,
        turns: int | None = None,
    ) -> list[BaseMessage]:
        """Retrieve recent conversation turns as LangChain HumanMessage/AIMessage objects."""
        raw = self.get_history(tenant_id, conversation_id, turns=turns)
        return [
            HumanMessage(content=item["content"])
            if item["role"] == "user"
            else AIMessage(content=item["content"])
            for item in raw
        ]

    def list_conversations(
        self,
        tenant_id: str,
        *,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """List recent conversations for a tenant ordered by most recent message."""
        tenant = _normalize_tenant_id(tenant_id)
        row_limit = max(1, int(limit))
        with self._get_obs().trace_span(
            "memory.list_conversations",
            input_value={"tenant_id": tenant, "limit": row_limit},
        ) as span:
            with connection() as conn:
                rows = conn.execute(
                    _LIST_CONVERSATIONS_RANKED_SQL,
                    (tenant, row_limit),
                ).fetchall()
            results = [dict(row) for row in rows]
            span.set_attribute("memory.conversation_count", len(results))
            span.set_output({"conversations": len(results)})
            return results

    def clear_conversation(
        self,
        tenant_id: str,
        conversation_id: uuid.UUID | str,
    ) -> int:
        """Delete all stored messages for a tenant conversation and return deleted count."""
        tenant = _normalize_tenant_id(tenant_id)
        conv_id = _normalize_conversation_id(conversation_id)
        with self._get_obs().trace_span(
            "memory.clear_conversation",
            input_value={"tenant_id": tenant, "conversation_id": str(conv_id)},
        ) as span:
            with connection() as conn:
                cur = conn.execute(_DELETE_CONVERSATION_SQL, (tenant, conv_id))
                deleted = int(cur.rowcount or 0)
                conn.commit()
            span.set_attribute("memory.deleted_count", deleted)
            span.set_output({"deleted": deleted})
            return deleted


@lru_cache
def memory() -> ConversationMemory:
    """Return a cached ConversationMemory instance configured from settings."""
    return ConversationMemory()


def load_history(
    tenant_id: str,
    conversation_id: uuid.UUID | str,
    *,
    turns: int | None = None,
    include_metadata: bool = False,
) -> list[dict[str, Any]]:
    """Load recent chronological conversation messages from PostgreSQL."""
    return memory().get_history(
        tenant_id,
        conversation_id,
        turns=turns,
        include_metadata=include_metadata,
    )


def save_message(
    tenant_id: str,
    conversation_id: uuid.UUID | str,
    role: str,
    content: str,
) -> dict[str, Any]:
    """Persist one conversation message to PostgreSQL."""
    return memory().append_message(tenant_id, conversation_id, role, content)


def save_turn(
    tenant_id: str,
    conversation_id: uuid.UUID | str,
    question: str,
    answer: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Persist one user/assistant turn atomically in PostgreSQL."""
    return memory().save_turn(tenant_id, conversation_id, question, answer)


def list_conversations(tenant_id: str, *, limit: int = 20) -> list[dict[str, Any]]:
    """List recent conversations for a tenant."""
    return memory().list_conversations(tenant_id, limit=limit)


def clear_history(tenant_id: str, conversation_id: uuid.UUID | str) -> int:
    """Delete all persisted messages for a tenant conversation."""
    return memory().clear_conversation(tenant_id, conversation_id)
