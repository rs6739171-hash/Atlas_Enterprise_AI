"""FastAPI entrypoint defining API routes and core request dependencies."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import time
from typing import Any, Literal

from fastapi import BackgroundTasks, Depends, FastAPI, Query, Request, status
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from app.backend import services
from app.backend.auth import Principal, get_principal, parse_uuid
from app.backend.metrics import (
    build_metrics_payload,
    format_prometheus_metrics,
    metrics_recorder,
)
from app.backend.schemas import (
    ApprovalCreateRequest,
    ApprovalDecisionRequest,
    ChatRequest,
    ChatResponse,
    FeedbackRequest,
    IngestRequest,
    PresignUploadRequest,
    PresignUploadResponse,
    RegisterDocumentRequest,
)
from app.db import close_pool
from app.memory import clear_history, list_conversations, load_history
from app.observability import observability


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        yield
    finally:
        try:
            close_pool()
        except Exception:
            pass
        try:
            observability().shutdown()
        except Exception:
            pass


app = FastAPI(
    title="Atlas Enterprise AI",
    version="0.1.0",
    description="Enterprise RAG API with S3 uploads, ingestion, chat, HITL approvals, and metrics.",
    lifespan=lifespan,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


_IGNORED_METRIC_PATHS = frozenset({"/health", "/metrics", "/favicon.ico"})


@app.middleware("http")
async def track_request_metrics(request: Request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    route = request.scope.get("route")
    path_label = getattr(route, "path", request.url.path)
    is_poll = request.headers.get("x-atlas-poll") == "1"
    if not is_poll and path_label not in _IGNORED_METRIC_PATHS and not request.url.path.startswith("/static"):
        metrics_recorder.record_request(
            f"{request.method} {path_label}", response.status_code, elapsed_ms
        )
    return response


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health(check_db: bool = False) -> dict[str, Any]:
    return services.health_status(check_db=check_db)


@app.post("/uploads/presign", response_model=PresignUploadResponse)
def presign_upload(
    body: PresignUploadRequest,
    principal: Principal = Depends(get_principal),
) -> PresignUploadResponse:
    return services.create_presigned_upload(body, principal)


@app.post("/documents", status_code=status.HTTP_201_CREATED)
def register_document(
    body: RegisterDocumentRequest,
    principal: Principal = Depends(get_principal),
) -> dict[str, Any]:
    return services.register_document(body, principal)


@app.get("/documents")
def list_documents(
    doc_status: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    principal: Principal = Depends(get_principal),
) -> list[dict[str, Any]]:
    return services.list_documents(principal, doc_status=doc_status, limit=limit)


@app.get("/documents/{document_id}")
def get_document(
    document_id: str,
    principal: Principal = Depends(get_principal),
) -> dict[str, Any]:
    return services.get_document(document_id, principal)


@app.delete("/documents/{document_id}")
def retire_document(
    document_id: str,
    principal: Principal = Depends(get_principal),
) -> dict[str, Any]:
    return services.retire_document(document_id, principal)


@app.post("/ingest/pending")
def ingest_pending(
    body: IngestRequest | None = None,
    principal: Principal = Depends(get_principal),
) -> dict[str, Any]:
    return services.ingest_pending_documents(body or IngestRequest(), principal)


@app.post("/ingest/{document_id}")
def ingest_document_route(
    document_id: str,
    background_tasks: BackgroundTasks,
    body: IngestRequest | None = None,
    principal: Principal = Depends(get_principal),
) -> dict[str, Any]:
    return services.ingest_single_document(
        document_id, body or IngestRequest(), background_tasks, principal
    )


@app.post("/chat", response_model=ChatResponse)
def chat_route(
    body: ChatRequest,
    principal: Principal = Depends(get_principal),
) -> ChatResponse:
    return services.handle_chat(body, principal)


@app.get("/conversations")
def list_conversations_route(
    limit: int = Query(default=20, ge=1, le=100),
    principal: Principal = Depends(get_principal),
) -> list[dict[str, Any]]:
    return list_conversations(principal.tenant, limit=limit)


@app.get("/conversations/{conversation_id}")
def get_conversation_route(
    conversation_id: str,
    turns: int | None = Query(default=None, ge=1, le=50),
    principal: Principal = Depends(get_principal),
) -> list[dict[str, Any]]:
    conv_id = parse_uuid(conversation_id, "conversation_id")
    return load_history(principal.tenant, conv_id, turns=turns, include_metadata=True)


@app.delete("/conversations/{conversation_id}")
def delete_conversation_route(
    conversation_id: str,
    principal: Principal = Depends(get_principal),
) -> dict[str, Any]:
    conv_id = parse_uuid(conversation_id, "conversation_id")
    return {"conversation_id": str(conv_id), "deleted": clear_history(principal.tenant, conv_id)}


@app.post("/feedback", status_code=status.HTTP_201_CREATED)
def feedback_route(
    body: FeedbackRequest,
    principal: Principal = Depends(get_principal),
) -> dict[str, Any]:
    return services.submit_feedback(body, principal)


@app.get("/approvals")
def list_approvals_route(
    approval_status: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    principal: Principal = Depends(get_principal),
) -> list[dict[str, Any]]:
    return services.list_approvals(principal, approval_status=approval_status, limit=limit)


@app.post("/approvals", status_code=status.HTTP_201_CREATED)
def create_approval_route(
    body: ApprovalCreateRequest,
    principal: Principal = Depends(get_principal),
) -> dict[str, Any]:
    return services.create_approval(body, principal)


@app.get("/approvals/{approval_id}")
def get_approval_route(
    approval_id: str,
    principal: Principal = Depends(get_principal),
) -> dict[str, Any]:
    return services.get_approval(approval_id, principal)


@app.post("/approvals/{approval_id}/decision")
def decide_approval_route(
    approval_id: str,
    body: ApprovalDecisionRequest,
    principal: Principal = Depends(get_principal),
) -> dict[str, Any]:
    return services.decide_approval(approval_id, body, principal)


@app.get("/metrics")
def metrics_route(
    format: Literal["json", "prometheus"] = "json",
    principal: Principal = Depends(get_principal),
):
    if format == "prometheus":
        return PlainTextResponse(format_prometheus_metrics(principal.tenant))
    return build_metrics_payload(principal.tenant)
