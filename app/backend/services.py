"""Business logic and PostgreSQL/RAG/ingestion orchestration for FastAPI routes."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import uuid

from fastapi import BackgroundTasks, HTTPException, status

from app.aws import (
    ensure_local_document,
    generate_presigned_put,
    resolve_s3_config,
    validate_s3_key,
)
from app.backend.auth import Principal, parse_uuid
from app.backend.metrics import metrics_recorder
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
from app.db import audit, connection
from app.graph import chat as run_rag_chat
from app.memory import load_history, new_conversation_id, save_turn
from app.vector import vector_store
from worker.ingest import CHUNK_SIZE, OVERLAP, ingest_document


def health_status(*, check_db: bool = False) -> dict[str, Any]:
    """Return service, S3 configuration, and optional PostgreSQL connectivity status."""
    bucket, region = resolve_s3_config()
    payload: dict[str, Any] = {
        "status": "ok",
        "s3_bucket": bucket,
        "aws_region": region,
    }
    if check_db:
        try:
            with connection() as conn:
                conn.execute("SELECT 1").fetchone()
            payload["database"] = "ok"
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Database health check failed: {exc}",
            ) from exc
    return payload


def create_presigned_upload(
    body: PresignUploadRequest,
    principal: Principal,
) -> PresignUploadResponse:
    """Create a pending document row in PostgreSQL and issue a presigned S3 PUT URL."""
    doc_id = uuid.uuid4()
    presigned = generate_presigned_put(
        tenant_id=principal.tenant,
        document_id=doc_id,
        filename=body.filename,
        content_type=body.content_type,
        size_bytes=body.size_bytes,
        expires_in=body.expires_in,
    )
    allowed_groups = [g.strip() for g in body.allowed_groups if g.strip()] or ["all"]
    safe_name = presigned["safe_name"]
    title = (body.title or Path(safe_name).stem).strip() or safe_name

    with connection() as conn:
        conn.execute(
            """
            INSERT INTO documents (id, tenant_id, title, owner_sub, allowed_groups, s3_key, status)
            VALUES (%s, %s, %s, %s, %s, %s, 'pending')
            """,
            (
                doc_id,
                principal.tenant,
                title,
                principal.subject,
                allowed_groups,
                presigned["s3_key"],
            ),
        )
        audit(
            conn,
            principal.subject,
            principal.tenant,
            "upload_presigned",
            {
                "document_id": str(doc_id),
                "s3_key": presigned["s3_key"],
                "bucket": presigned["bucket"],
            },
        )
        conn.commit()

    return PresignUploadResponse(
        document_id=doc_id,
        bucket=presigned["bucket"],
        region=presigned["region"],
        s3_key=presigned["s3_key"],
        upload_url=presigned["upload_url"],
        headers={"Content-Type": presigned["content_type"]},
        expires_in=body.expires_in,
        status="pending",
    )


def register_document(
    body: RegisterDocumentRequest,
    principal: Principal,
) -> dict[str, Any]:
    """Register an existing S3 or ATLAS_DOCS key in PostgreSQL for ingestion."""
    s3_key = validate_s3_key(body.s3_key)
    allowed_groups = [g.strip() for g in body.allowed_groups if g.strip()] or ["all"]
    doc_id = uuid.uuid4()

    with connection() as conn:
        row = conn.execute(
            """
            INSERT INTO documents (id, tenant_id, title, owner_sub, allowed_groups, s3_key, status)
            VALUES (%s, %s, %s, %s, %s, %s, 'pending')
            ON CONFLICT (s3_key) DO UPDATE SET
                title = EXCLUDED.title,
                allowed_groups = EXCLUDED.allowed_groups,
                status = 'pending',
                current_version = documents.current_version + 1
            WHERE documents.tenant_id = EXCLUDED.tenant_id
            RETURNING id, tenant_id, title, owner_sub, allowed_groups, s3_key,
                      status, current_version, created_at
            """,
            (
                doc_id,
                principal.tenant,
                body.title.strip(),
                principal.subject,
                allowed_groups,
                s3_key,
            ),
        ).fetchone()
        if row is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="s3_key is already registered to another tenant.",
            )
        audit(
            conn,
            principal.subject,
            principal.tenant,
            "document_registered",
            {"document_id": str(row["id"]), "s3_key": s3_key},
        )
        conn.commit()
    return dict(row)


def list_documents(
    principal: Principal,
    *,
    doc_status: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """List documents visible to the principal within their tenant."""
    clauses = ["tenant_id = %s"]
    params: list[Any] = [principal.tenant]
    if doc_status:
        clauses.append("status = %s")
        params.append(doc_status)
    if not principal.is_admin:
        clauses.append("(owner_sub = %s OR allowed_groups && %s)")
        params.extend([principal.subject, principal.groups])
    params.append(limit)
    sql = f"""
        SELECT id, tenant_id, title, owner_sub, allowed_groups, s3_key,
               status, current_version, created_at
        FROM documents
        WHERE {' AND '.join(clauses)}
        ORDER BY created_at DESC
        LIMIT %s
    """
    with connection() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def get_document(document_id: str, principal: Principal) -> dict[str, Any]:
    """Fetch a single document while enforcing tenant and group ACL checks."""
    doc_uuid = parse_uuid(document_id, "document_id")
    with connection() as conn:
        row = conn.execute(
            """
            SELECT id, tenant_id, title, owner_sub, allowed_groups, s3_key,
                   status, current_version, created_at
            FROM documents
            WHERE id = %s AND tenant_id = %s
            """,
            (doc_uuid, principal.tenant),
        ).fetchone()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {doc_uuid} not found.",
        )
    doc = dict(row)
    if not principal.is_admin:
        permitted = set(principal.groups) & set(doc["allowed_groups"] or [])
        if doc["owner_sub"] != principal.subject and not permitted:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You are not authorized to access this document.",
            )
    return doc


def retire_document(document_id: str, principal: Principal) -> dict[str, Any]:
    """Delete document vectors from Pinecone and mark the PostgreSQL row retired."""
    doc = get_document(document_id, principal)
    doc_uuid = doc["id"]
    if not principal.is_admin and doc["owner_sub"] != principal.subject:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the document owner or an admin may retire this document.",
        )

    deleted_vectors = vector_store().delete_by_prefix(f"{doc_uuid}:")
    with connection() as conn:
        row = conn.execute(
            """
            UPDATE documents
            SET status = 'retired'
            WHERE id = %s AND tenant_id = %s
            RETURNING id, tenant_id, title, owner_sub, allowed_groups, s3_key,
                      status, current_version, created_at
            """,
            (doc_uuid, principal.tenant),
        ).fetchone()
        audit(
            conn,
            principal.subject,
            principal.tenant,
            "document_retired",
            {"document_id": str(doc_uuid), "deleted_vectors": deleted_vectors},
        )
        conn.commit()
    return {"document": dict(row), "deleted_vectors": deleted_vectors}


def _run_ingestion_job(
    document_id: uuid.UUID,
    s3_key: str,
    *,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
    namespace: str = "",
) -> dict[str, object]:
    local_path = ensure_local_document(s3_key)
    return ingest_document(
        document_id,
        file_path=local_path,
        chunk_size=chunk_size,
        overlap=overlap,
        namespace=namespace,
    )


def ingest_single_document(
    document_id: str,
    body: IngestRequest,
    background_tasks: BackgroundTasks,
    principal: Principal,
) -> dict[str, Any]:
    """Run or queue document ingestion for an authorized non-retired document."""
    if body.overlap >= body.chunk_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="overlap must be smaller than chunk_size.",
        )
    doc = get_document(document_id, principal)
    doc_uuid = doc["id"]
    if doc["status"] == "retired":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot ingest a retired document.",
        )

    if body.background:
        background_tasks.add_task(
            _run_ingestion_job,
            doc_uuid,
            doc["s3_key"],
            chunk_size=body.chunk_size,
            overlap=body.overlap,
            namespace=body.namespace,
        )
        return {"document_id": str(doc_uuid), "status": "queued"}

    try:
        return _run_ingestion_job(
            doc_uuid,
            doc["s3_key"],
            chunk_size=body.chunk_size,
            overlap=body.overlap,
            namespace=body.namespace,
        )
    except (FileNotFoundError, LookupError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


def ingest_pending_documents(
    body: IngestRequest,
    principal: Principal,
) -> dict[str, Any]:
    """Ingest all pending documents belonging to the caller's tenant."""
    if body.overlap >= body.chunk_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="overlap must be smaller than chunk_size.",
        )
    with connection() as conn:
        pending_rows = conn.execute(
            """
            SELECT id, s3_key
            FROM documents
            WHERE tenant_id = %s AND status = 'pending'
            ORDER BY created_at ASC
            """,
            (principal.tenant,),
        ).fetchall()

    results: list[dict[str, Any]] = []
    for row in pending_rows:
        try:
            results.append(
                _run_ingestion_job(
                    row["id"],
                    row["s3_key"],
                    chunk_size=body.chunk_size,
                    overlap=body.overlap,
                    namespace=body.namespace,
                )
            )
        except Exception as exc:
            detail = getattr(exc, "detail", f"{type(exc).__name__}: {exc}")
            results.append(
                {
                    "document_id": str(row["id"]),
                    "status": "failed",
                    "error": str(detail),
                }
            )
    return {"processed": len(results), "results": results}


def handle_chat(body: ChatRequest, principal: Principal) -> ChatResponse:
    """Execute one guarded RAG turn, persist memory, and record HITL/audit outcomes."""
    conv_id = (
        parse_uuid(body.conversation_id, "conversation_id")
        if body.conversation_id
        else new_conversation_id()
    )
    history = load_history(principal.tenant, conv_id)
    result = run_rag_chat(principal, body.question, history=history)
    chat_status = str(result.get("status", "answered"))
    answer = str(result.get("answer", ""))
    sources = list(result.get("sources") or [])
    metrics_recorder.record_chat_status(chat_status)

    approval_id: uuid.UUID | None = None
    if chat_status in {"answered", "no_evidence"} and answer.strip():
        save_turn(principal.tenant, conv_id, body.question, answer)
    elif chat_status == "hitl_required":
        with connection() as conn:
            row = conn.execute(
                """
                INSERT INTO approvals (tenant_id, requester, question, status)
                VALUES (%s, %s, %s, 'pending')
                RETURNING id
                """,
                (principal.tenant, principal.subject, body.question),
            ).fetchone()
            approval_id = row["id"] if row else None
            audit(
                conn,
                principal.subject,
                principal.tenant,
                "approval_requested",
                {"approval_id": str(approval_id), "conversation_id": str(conv_id)},
            )
            conn.commit()
    elif chat_status == "blocked":
        with connection() as conn:
            audit(
                conn,
                principal.subject,
                principal.tenant,
                "guardrail_blocked",
                {"conversation_id": str(conv_id), "status": chat_status},
            )
            conn.commit()

    return ChatResponse(
        conversation_id=conv_id,
        answer=answer,
        sources=sources,
        status=chat_status,
        approval_id=approval_id,
    )


def submit_feedback(body: FeedbackRequest, principal: Principal) -> dict[str, Any]:
    """Persist user rating and note to the PostgreSQL feedback table."""
    with connection() as conn:
        row = conn.execute(
            """
            INSERT INTO feedback (tenant_id, actor, rating, note)
            VALUES (%s, %s, %s, %s)
            RETURNING id, tenant_id, actor, rating, note, created_at
            """,
            (principal.tenant, principal.subject, body.rating, body.note),
        ).fetchone()
        conn.commit()
    return dict(row)


def list_approvals(
    principal: Principal,
    *,
    approval_status: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """List HITL approval requests for the tenant."""
    clauses = ["tenant_id = %s"]
    params: list[Any] = [principal.tenant]
    if approval_status:
        clauses.append("status = %s")
        params.append(approval_status)
    params.append(limit)
    sql = f"""
        SELECT id, tenant_id, requester, question, status, reviewer, created_at, reviewed_at
        FROM approvals
        WHERE {' AND '.join(clauses)}
        ORDER BY created_at DESC
        LIMIT %s
    """
    with connection() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def create_approval(
    body: ApprovalCreateRequest,
    principal: Principal,
) -> dict[str, Any]:
    """Create a pending HITL approval request and audit log entry."""
    with connection() as conn:
        row = conn.execute(
            """
            INSERT INTO approvals (tenant_id, requester, question, status)
            VALUES (%s, %s, %s, 'pending')
            RETURNING id, tenant_id, requester, question, status, reviewer, created_at, reviewed_at
            """,
            (principal.tenant, principal.subject, body.question),
        ).fetchone()
        audit(
            conn,
            principal.subject,
            principal.tenant,
            "approval_requested",
            {"approval_id": str(row["id"])},
        )
        conn.commit()
    return dict(row)


def get_approval(approval_id: str, principal: Principal) -> dict[str, Any]:
    """Fetch a single HITL approval scoped to the caller's tenant."""
    aid = parse_uuid(approval_id, "approval_id")
    with connection() as conn:
        row = conn.execute(
            """
            SELECT id, tenant_id, requester, question, status, reviewer, created_at, reviewed_at
            FROM approvals
            WHERE id = %s AND tenant_id = %s
            """,
            (aid, principal.tenant),
        ).fetchone()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Approval {aid} not found.",
        )
    return dict(row)


def decide_approval(
    approval_id: str,
    body: ApprovalDecisionRequest,
    principal: Principal,
) -> dict[str, Any]:
    """Approve or reject a pending HITL approval and record the audit event."""
    aid = parse_uuid(approval_id, "approval_id")
    with connection() as conn:
        existing = conn.execute(
            "SELECT status FROM approvals WHERE id = %s AND tenant_id = %s",
            (aid, principal.tenant),
        ).fetchone()
        if existing is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Approval {aid} not found.",
            )
        if existing["status"] != "pending":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Approval {aid} has already been {existing['status']}.",
            )
        row = conn.execute(
            """
            UPDATE approvals
            SET status = %s, reviewer = %s, reviewed_at = now()
            WHERE id = %s AND tenant_id = %s
            RETURNING id, tenant_id, requester, question, status, reviewer, created_at, reviewed_at
            """,
            (body.decision, principal.subject, aid, principal.tenant),
        ).fetchone()
        audit(
            conn,
            principal.subject,
            principal.tenant,
            f"approval_{body.decision}",
            {"approval_id": str(aid), "note": body.note or ""},
        )
        conn.commit()
    return dict(row)
