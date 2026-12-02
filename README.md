# Atlas Enterprise AI

Multi-tenant enterprise RAG assistant built with **FastAPI**, **LangGraph**, **NeMo Guardrails (Colang)**, **Google Gemini**, **Pinecone**, **PostgreSQL**, **AWS S3**, **Terraform**, **GlassFlow Rius**, and a **React 18** glassmorphic dashboard.

## Architecture

- **Guarded RAG Workflow (`app/graph.py`)**:
  - `guard` → NeMo Guardrails Colang input rails (`prompt injection`, `sensitive query`, `PII`, `HITL action`).
  - `greeting` → Polite conversational replies for greetings/pleasantries without requiring document evidence.
  - `retrieve` → Query embedding + Pinecone similarity search filtered by `tenant_id`, `allowed_groups`, and `min_relevance`.
  - `generate` → Grounded Gemini response with inline passage citations (`[1]`, `[2]`) and bounded conversation history.
  - `validate` → NeMo Guardrails Colang output rails before returning the answer.
- **Ingestion Pipeline (`worker/ingest.py`)**:
  - Extracts text from `.pdf`, `.docx`, `.txt`, and `.md`, splits into overlapping chunks (`CHUNK_SIZE = 1200`, `OVERLAP = 180`), embeds via Gemini, upserts vectors to Pinecone, updates document status in PostgreSQL (`pending` → `processing` → `ready` / `failed`), and logs audit events.
- **Persistent Memory & Governance (`app/memory.py`, `infra/schema.py`, `app/db.py`)**:
  - Uses `psycopg_pool.ConnectionPool` over PostgreSQL tables: `documents`, `chat_messages`, `approvals`, `feedback`, and `audit_events`.
- **Observability (`app/observability.py`)**:
  - GlassFlow Rius tracing across embeddings, LLM generations, Pinecone retrieval, guardrails, memory operations, and ingestion stages.
- **Frontend (`app/static/`)**:
  - Zero-build React 18 + `htm` SPA served at `/` with a live 4-second auto-polling background pipeline monitor, presigned S3 upload flow, chat with citations & session history, HITL approvals, and metrics inspection.

## Project Structure

```text
Atlas_Enterprise_AI/
├── app/
│   ├── main.py                  # FastAPI entrypoint, middleware, static mount & routes
│   ├── aws.py                   # S3 config resolution, SigV4 presigned PUT, S3 downloads
│   ├── config.py                # Pydantic Settings (.env)
│   ├── db.py                    # psycopg ConnectionPool & audit helper
│   ├── graph.py                 # LangGraph RAG + greeting + guardrail workflow
│   ├── guardrails.py            # NeMo Guardrails runner & PII redaction
│   ├── guardrails_config/       # Colang (guardrails.co) & config.yml
│   ├── memory.py                # PostgreSQL short-term conversation memory
│   ├── models.py                # Gemini LLM & embedding ModelManager
│   ├── observability.py         # GlassFlow Rius instrumentation & LangChain callback
│   ├── vector.py                # Pinecone index, upsert, ACL search, deletion
│   ├── backend/                 # auth.py, schemas.py, metrics.py, services.py
│   └── static/                  # index.html, css/styles.css, js/app.js
├── infra/schema.py              # SQLModel/SQLAlchemy PostgreSQL schema & DDL helpers
├── scripts/init_db.py           # Idempotent PostgreSQL table initializer
├── terraform/main.tf            # AWS S3 bucket, public access block, CORS & ATLAS_DOCS sync
├── worker/
│   ├── ingest.py                # Document extraction, chunking, embedding & Pinecone upsert
│   └── main.tf                  # Terraform S3 download configuration into worker/downloads
└── tests/test_integrations.py   # Integration smoke tests
```

## Setup

### 1. Install Dependencies

Requires Python `>=3.12` and [`uv`](https://docs.astral.sh/uv/):

```powershell
uv sync
```

### 2. Configure Environment (`.env`)

Provide credentials and settings in `.env` at the project root:

- **Gemini**: `GEMINI_API_KEY`, `EMBED_DIM`, `GEMINI_MODEL`, `GEMINI_EMBEDDING_MODEL`
- **Pinecone**: `PINECONE_API_KEY`, `PINECONE_INDEX_HOST`, `PINECONE_CLOUD`, `PINECONE_REGION`, `PINECONE_READY_TIMEOUT`, `PINECONE_INDEX_NAME`
- **PostgreSQL**: `POSTGRES_DATABASE_URL`, `POSTGRES_HOST`, `POSTGRES_PORT`, `database`, `user`
- **Rius**: `RIUS_API_KEY`, `RIUS_SERVICE_NAME`, `RIUS_DISABLED`, `RIUS_CAPTURE_CONTENT`
- **AWS S3 (optional override)**: `S3_BUCKET` (otherwise read from `terraform/terraform.tfstate`), `AWS_REGION` (defaults to `ap-south-1`), plus standard AWS credentials (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, or AWS profile).

### 3. Initialize PostgreSQL Schema

```powershell
.\.venv\Scripts\python.exe scripts/init_db.py
```

### 4. Provision AWS S3 Bucket (Terraform)

```powershell
terraform -chdir=terraform init
terraform -chdir=terraform apply
```

## Running the Application

Start FastAPI and the React dashboard:

```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
```

Or via `uv`:

```powershell
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

- **Dashboard**: `http://127.0.0.1:8000/`
- **Swagger / OpenAPI**: `http://127.0.0.1:8000/docs`
- **Health Check**: `http://127.0.0.1:8000/health?check_db=true`

## API Endpoints

Requests accept multi-tenant identity headers: `X-Tenant-Id`, `X-User-Sub`, `X-User-Groups` (comma-separated), and `X-User-Role` (`user` or `admin`).

| Method & Path | Description |
| --- | --- |
| `GET /` | Serves the React dashboard (`app/static/index.html`) |
| `GET /health` | Service & S3 config status (`?check_db=true` tests PostgreSQL) |
| `POST /uploads/presign` | Creates a `pending` document row and returns a SigV4 presigned S3 `PUT` URL |
| `POST /documents` | Registers an existing S3 or `ATLAS_DOCS` key in PostgreSQL |
| `GET /documents` | Lists tenant documents filtered by group ACLs (`?status=`, `?limit=`) |
| `GET /documents/{document_id}` | Fetches document metadata (with tenant & group ACL check) |
| `DELETE /documents/{document_id}` | Deletes Pinecone vectors by prefix and marks document `retired` |
| `POST /ingest/{document_id}` | Ingests a document (`background: true` queues via `BackgroundTasks`) |
| `POST /ingest/pending` | Batch-ingests all `pending` documents for the caller's tenant |
| `POST /chat` | Runs guarded LangGraph RAG, saves turns, and auto-creates HITL approvals |
| `GET /conversations` | Lists tenant conversations from PostgreSQL |
| `GET /conversations/{conversation_id}` | Loads conversation message history |
| `DELETE /conversations/{conversation_id}` | Clears conversation history |
| `POST /feedback` | Submits user rating (`-1` to `1`) and note |
| `GET /approvals` | Lists HITL approval requests (`?status=`) |
| `POST /approvals` | Creates a pending HITL approval request |
| `GET /approvals/{approval_id}` | Fetches a single approval request |
| `POST /approvals/{approval_id}/decision` | Approves or rejects a pending approval (`approved` / `rejected`) |
| `GET /metrics` | Returns runtime + PostgreSQL metrics (`?format=prometheus` for text format) |

## Worker CLI & Tests

Run the ingestion worker directly:

```powershell
.\.venv\Scripts\python.exe worker/ingest.py --pending
.\.venv\Scripts\python.exe worker/ingest.py --document-id <UUID>
```

Run integration smoke tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
