"""AWS S3 presigned upload, download fallback, and Terraform/env bucket resolution."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any
import uuid

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError
from fastapi import HTTPException, status

from app.config import settings
from worker.ingest import DOWNLOAD_DIR, resolve_document_path

ROOT_DIR = Path(__file__).resolve().parent.parent
TERRAFORM_MAIN = ROOT_DIR / "terraform" / "main.tf"
TERRAFORM_STATE = ROOT_DIR / "terraform" / "terraform.tfstate"

ALLOWED_EXTENSIONS: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".doc": "application/msword",
    ".txt": "text/plain",
    ".md": "text/markdown",
}
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_TF_REGION_RE = re.compile(r'region\s*=\s*"([^"]+)"')


def resolve_s3_config() -> tuple[str | None, str]:
    """Resolve S3 bucket name and AWS region from env vars or Terraform files."""
    bucket = (
        os.getenv("S3_BUCKET")
        or os.getenv("ATLAS_S3_BUCKET")
        or os.getenv("AWS_S3_BUCKET")
        or ""
    ).strip()
    region = (
        os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or ""
    ).strip()

    if not bucket and TERRAFORM_STATE.is_file():
        try:
            state = json.loads(TERRAFORM_STATE.read_text(encoding="utf-8"))
            bucket = str(
                state.get("outputs", {}).get("bucket_name", {}).get("value") or ""
            ).strip()
        except Exception:
            bucket = ""

    if not region and TERRAFORM_MAIN.is_file():
        match = _TF_REGION_RE.search(TERRAFORM_MAIN.read_text(encoding="utf-8"))
        if match:
            region = match.group(1).strip()

    return (bucket or None), (region or "ap-south-1")


def require_bucket_and_region() -> tuple[str, str]:
    """Return configured (bucket, region) or raise HTTP 503."""
    bucket, region = resolve_s3_config()
    if not bucket:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="S3 bucket is not configured. Set S3_BUCKET or apply terraform/main.tf.",
        )
    return bucket, region


def build_s3_client(region: str) -> Any:
    """Create a regional SigV4 S3 client using virtual-hosted addressing."""
    return boto3.client(
        "s3",
        region_name=region,
        endpoint_url=f"https://s3.{region}.amazonaws.com",
        config=BotoConfig(signature_version="s3v4", s3={"addressing_style": "virtual"}),
    )


def sanitize_filename(filename: str) -> tuple[str, str]:
    """Validate extension and return (safe_filename, extension)."""
    raw = filename.strip()
    if not raw or "/" in raw or "\\" in raw or ".." in raw:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="filename must be a plain filename without directory segments.",
        )
    ext = Path(raw).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file extension {ext!r}. Allowed: {allowed}.",
        )
    safe = _SAFE_FILENAME_RE.sub("_", raw).strip("._")
    if not safe or not safe.lower().endswith(ext):
        safe = f"document{ext}"
    return safe, ext


def validate_s3_key(s3_key: str) -> str:
    """Validate a raw S3 key for registration and return its normalized form."""
    cleaned = s3_key.strip().lstrip("/")
    if not cleaned or ".." in Path(cleaned).parts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid s3_key path.",
        )
    ext = Path(cleaned).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported document extension {ext!r}.",
        )
    return cleaned


def generate_presigned_put(
    *,
    tenant_id: str,
    document_id: uuid.UUID,
    filename: str,
    content_type: str | None = None,
    size_bytes: int | None = None,
    expires_in: int = 900,
) -> dict[str, Any]:
    """Validate upload metadata and generate a presigned S3 PUT URL."""
    cfg = settings()
    if size_bytes is not None and size_bytes > cfg.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File size exceeds max_upload_bytes ({cfg.max_upload_bytes} bytes).",
        )

    safe_name, ext = sanitize_filename(filename)
    resolved_type = content_type or ALLOWED_EXTENSIONS[ext]
    bucket, region = require_bucket_and_region()
    s3_key = f"{tenant_id}/{document_id}/{safe_name}"

    client = build_s3_client(region)
    try:
        if boto3.Session(region_name=region).get_credentials() is None:
            raise NoCredentialsError()
        upload_url = client.generate_presigned_url(
            "put_object",
            Params={"Bucket": bucket, "Key": s3_key, "ContentType": resolved_type},
            ExpiresIn=expires_in,
            HttpMethod="PUT",
        )
    except NoCredentialsError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AWS credentials are not configured for S3 presigned URL generation.",
        ) from exc
    except BotoCoreError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to generate presigned S3 upload URL: {exc}",
        ) from exc

    return {
        "safe_name": safe_name,
        "bucket": bucket,
        "region": region,
        "s3_key": s3_key,
        "upload_url": upload_url,
        "content_type": resolved_type,
    }


def download_from_s3(s3_key: str) -> Path:
    """Download an object from S3 into worker/downloads while preventing path traversal."""
    bucket, region = require_bucket_and_region()
    base_dir = DOWNLOAD_DIR.resolve()
    target = (base_dir / s3_key).resolve()
    if not target.is_relative_to(base_dir):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid s3_key path.",
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    client = build_s3_client(region)
    try:
        client.download_file(bucket, s3_key, str(target))
    except NoCredentialsError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AWS credentials are not configured for S3 access.",
        ) from exc
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in {"404", "NoSuchKey"}:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"S3 object {s3_key!r} was not found in bucket {bucket!r}.",
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"S3 download failed: {exc}",
        ) from exc
    except BotoCoreError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"S3 client error: {exc}",
        ) from exc
    return target


def ensure_local_document(s3_key: str) -> Path:
    """Locate a document locally in worker/downloads or ATLAS_DOCS, else fetch from S3."""
    try:
        return resolve_document_path(s3_key)
    except FileNotFoundError:
        return download_from_s3(s3_key)
