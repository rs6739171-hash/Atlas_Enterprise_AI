"""Pydantic request and response schemas for the FastAPI backend."""

from __future__ import annotations

from typing import Any, Literal
import uuid

from pydantic import BaseModel, Field

from worker.ingest import CHUNK_SIZE, OVERLAP


class PresignUploadRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    title: str | None = Field(default=None, max_length=255)
    content_type: str | None = None
    size_bytes: int | None = Field(default=None, ge=1)
    allowed_groups: list[str] = Field(default_factory=lambda: ["all"])
    expires_in: int = Field(default=900, ge=60, le=3600)


class PresignUploadResponse(BaseModel):
    document_id: uuid.UUID
    bucket: str
    region: str
    s3_key: str
    upload_url: str
    method: Literal["PUT"] = "PUT"
    headers: dict[str, str]
    expires_in: int
    status: str


class RegisterDocumentRequest(BaseModel):
    title: str = Field(min_length=1, max_length=255)
    s3_key: str = Field(min_length=1, max_length=512)
    allowed_groups: list[str] = Field(default_factory=lambda: ["all"])


class IngestRequest(BaseModel):
    chunk_size: int = Field(default=CHUNK_SIZE, gt=0, le=8000)
    overlap: int = Field(default=OVERLAP, ge=0, le=2000)
    namespace: str = ""
    background: bool = False


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=8000)
    conversation_id: str | None = None


class ChatResponse(BaseModel):
    conversation_id: uuid.UUID
    answer: str
    sources: list[dict[str, Any]]
    status: str
    approval_id: uuid.UUID | None = None


class FeedbackRequest(BaseModel):
    rating: int = Field(ge=-1, le=1)
    note: str = Field(default="", max_length=2000)


class ApprovalCreateRequest(BaseModel):
    question: str = Field(min_length=1, max_length=8000)


class ApprovalDecisionRequest(BaseModel):
    decision: Literal["approved", "rejected"]
    note: str | None = Field(default=None, max_length=1000)
