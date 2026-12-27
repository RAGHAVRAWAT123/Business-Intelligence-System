# InsightFlow AI

InsightFlow AI is a guarded business-intelligence system for the public Brazilian E-Commerce (Olist) dataset. It combines:

- **PostgreSQL** for structured Olist data
- **LangGraph** for bounded multi-agent workflow planning
- **Groq** for natural-language planning and answer generation
- **Pinecone** with local SentenceTransformers embeddings for retrieved evidence
- **FastAPI** for the HTTP API
- **Streamlit** for a conversational web UI
- **MCP stdio** for local tool-based access
- **Optional PostgreSQL conversation memory**

The system is fail-closed around SQL and privacy rules. It generates aggregate-only, read-only SQL for approved tables and dimensions, rejects mutations and record-level data, checks the database role, and redacts common PII before provider calls or ingestion.

## Architecture

```mermaid
flowchart LR
    U[Streamlit UI] -->|HTTP| A[FastAPI]
    C[MCP stdio client] -->|MCP| M[MCP server]
    A --> S[Business service]
    M --> S
    S --> G[LangGraph supervisor]
    G --> SQL[Guarded SQL agent]
    G --> RAG[RAG agent]
    G --> AN[Analytics agent]
    G --> RP[Report agent]
    SQL --> PG[(Olist PostgreSQL)]
    RAG --> E[384-d local embeddings]
    E --> PC[(Pinecone)]
    S --> MEM[(Optional memory PostgreSQL)]
    G --> GROQ[Groq]
```

## Features

- Natural-language routing to SQL, RAG, analytics, report, or hybrid workflows
- Standalone safe SQL and retrieval endpoints
- Aggregate SQL validation with parsing, schema, role, and privacy checks
- Minimum-customer-cohort suppression and bounded result limits
- Pinecone retrieval with source citations and English answer generation
- Deterministic analytics and report assembly
- Request IDs, readiness checks, concurrency limits, and API authentication
- Optional local-only, single-user conversation history
- Docker Compose deployment for PostgreSQL, API, and UI

## Repository layout

| Path | Purpose |
|---|---|
| `backend/` | Backend package, configuration, database access, agents, API, MCP, RAG, security, and services |
| `backend/agents/` | LangGraph workflow, supervisor, SQL, RAG, analytics, report, and final-answer agents |
| `backend/api/` | FastAPI application, request/response models, health and readiness endpoints |
| `backend/mcp/` | Local stdio MCP server and tool definitions |
| `backend/rag/` | Embedding initialization, document/review ingestion, Pinecone access, and retrieval |
| `backend/security/` | Structured PII redaction helpers |
| `backend/services/` | Business orchestration, SQL execution, memory, readiness, and request execution |
| `frontend/` | Streamlit application, HTTP client, session/memory integration, charts, and execution-flow display |
| `scripts/` | Dataset download/load, schema, ingestion, memory setup, and verification utilities |
| `tests/` | Unit and integration-style pytest coverage for agents, API, database, RAG, MCP, memory, PII, and UI |
| `Dockerfile` | Python 3.12 backend/container image |
| `docker-compose.yml` | PostgreSQL, API, and Streamlit services |
| `.env.example` | Full environment-variable template |
| `requirements.txt` | Python dependencies |

## Prerequisites

- Python 3.12
- PostgreSQL 17 or newer for transactional timeout support
- Docker Desktop and Docker Compose for the container workflow
- A Groq API key and model name
- A Pinecone API key
- Kaggle credentials if the Olist CSV files are not already downloaded

## Configuration

Copy the environment template:

```powershell
cd "c:\Users\ragha\Downloads\Business Intelligence System\raghav-rawat-3222637-main-insightflow-mcp\insightflow-mcp"
Copy-Item .env.example .env
```

At minimum, configure:

```dotenv
DB_HOST=localhost
DB_PORT=5432
DB_NAME=insightflow
DB_USER=postgres
DB_PASSWORD=<database-admin-password>
DB_SSLMODE=prefer

PINECONE_API_KEY=<pinecone-key>
PINECONE_INDEX_NAME=insightflow-rag-multilingual
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1

GROQ_API_KEY=<groq-key>
GROQ_MODEL=<supported-groq-model>

SQL_DB_USER=<dedicated-readonly-role>
SQL_DB_PASSWORD=<readonly-role-password>
```

Keep the API key optional for local use. Set `INSIGHTFLOW_API_KEY` for authenticated deployments and send it as `X-API-Key`. The UI reads that key server-side and never exposes provider credentials to browser input.

Never use `DB_USER` or an administrative role for `SQL_DB_USER`. The SQL executor requires:

- No superuser or role/database-create privileges
- No write privileges outside approved Olist tables
- Read-only transaction/session settings
- No unrelated table or schema privileges

## Docker quick start

1. Create `.env` from `.env.example` and fill in provider credentials.
2. Set the Compose-only PostgreSQL password:

```powershell
$env:DOCKER_POSTGRES_PASSWORD="<strong-local-password>"
docker compose up -d postgres
```

Set `DB_HOST=postgres` and `DB_PORT=5432` in `.env` for Docker networking. Set `DB_PASSWORD` to the same value as `DOCKER_POSTGRES_PASSWORD`.

Start the application:

```powershell
docker compose up --build -d backend frontend
```

Open:

- UI: http://127.0.0.1:8502
- API docs: http://127.0.0.1:8001/docs
- Health: http://127.0.0.1:8001/health
- Readiness: http://127.0.0.1:8001/ready

Stop services:

```powershell
docker compose down
```

Remove the PostgreSQL and embedding volumes with:

```powershell
docker compose down -v
```

### Prepare the Docker database

The image does not include the Olist CSV data. Download and load it inside one temporary container:

```powershell
docker compose run --rm backend sh -lc "python scripts/download_data.py && python scripts/load_database.py && python scripts/verify_database.py"
```

For KaggleHub authentication, pass `KAGGLE_USERNAME` and `KAGGLE_KEY` in `.env`, or place a valid Kaggle token in the container environment.

Create the dedicated SQL role before using SQL/RAG workflows. It must be non-administrative and limited to the approved public tables, for example:

```sql
CREATE ROLE insightflow_readonly LOGIN PASSWORD '<password>';
GRANT CONNECT ON DATABASE insightflow TO insightflow_readonly;
GRANT USAGE ON SCHEMA public TO insightflow_readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO insightflow_readonly;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO insightflow_readonly;
REVOKE CREATE ON SCHEMA public FROM insightflow_readonly;
```

Then set `SQL_DB_USER=insightflow_readonly` and `SQL_DB_PASSWORD=<password>`.

## Local (non-Docker) setup

```powershell
cd "c:\Users\ragha\Downloads\Business Intelligence System\raghav-rawat-3222637-main-insightflow-mcp\insightflow-mcp"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Configure PostgreSQL and provider credentials in `.env`, then:

```powershell
python scripts/download_data.py
python scripts/load_database.py
python scripts/verify_database.py
```

Ingest bounded Olist review evidence:

```powershell
python scripts/ingest_documents.py --mode reviews --limit 1000
```

Review and local-document ingestion is explicitly separate. Supported document files are PDF, TXT, DOCX, and XLSX, and they must be under:

- `data/documents/`
- `data/uploads/`

For example:

```powershell
python scripts/ingest_documents.py --mode documents --file data/documents/example.pdf
```

Start the API:

```powershell
python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

Start the UI in a second terminal:

```powershell
python -m streamlit run frontend/streamlit_app.py --server.address=127.0.0.1 --server.port=8501
```

## API

Interactive documentation is available at `/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Process liveness |
| `GET` | `/ready` | Configuration and dependency readiness |
| `POST` | `/api/v1/query` | Complete routed workflow, optionally attached to conversation memory |
| `POST` | `/api/v1/sql` | Standalone guarded natural-language SQL |
| `POST` | `/api/v1/rag` | Standalone retrieval-grounded answer |
| `POST` | `/api/v1/conversations` | Create a local conversation |
| `GET` | `/api/v1/conversations` | List local conversations |
| `GET` | `/api/v1/conversations/{conversation_id}` | Retrieve conversation history |
| `DELETE` | `/api/v1/conversations/{conversation_id}` | Delete a conversation |

Example query:

```powershell
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/api/v1/query" `
  -Method Post `
  -ContentType "application/json" `
  -Headers @{ "X-API-Key" = "<api-key-if-configured>" } `
  -Body '{"question":"What are the top product categories by revenue?"}'
```

All mutating or provider-backed operations use bounded request execution. HTTP error bodies include a request ID and safe category/message fields.

## MCP stdio server

The MCP adapter exposes three tools:

- `ask_business_question`
- `ask_safe_sql_question`
- `search_customer_feedback`

Start the server:

```powershell
python -m backend.mcp.server
```

The stdio transport is for a trusted local process boundary. It does not add HTTP authentication or remote network access. Set `AGENT_TOOL_MODE=mcp` only if the LangGraph workflow itself should call SQL and RAG through the local MCP client instead of direct in-process adapters.

## Optional conversation memory

Conversation memory is local-only and isolated from the Olist database.

In `.env`:

```dotenv
MEMORY_ENABLED=true
MEMORY_MODE=local_single_user
MEMORY_DB_HOST=localhost
MEMORY_DB_PORT=5432
MEMORY_DB_NAME=insightflow_memory
MEMORY_DB_USER=<dedicated-memory-role>
MEMORY_DB_PASSWORD=<dedicated-memory-password>
MEMORY_DB_SSLMODE=prefer
MEMORY_RETENTION_DAYS=30
MEMORY_MAX_TURNS=50
MEMORY_CONTEXT_TURNS=8
```

The memory database and role must be separate from `DB_NAME`, `DB_USER`, and `SQL_DB_USER`. Create the database and role, then run:

```powershell
python scripts/setup_memory.py
```

Docker deployments should use the PostgreSQL service host and create the memory database/role in that service before running the setup script in a backend container.

## Testing

Run the complete test suite:

```powershell
python -m pytest -q
```

Useful focused suites:

```powershell
python -m pytest -q tests/test_database.py
python -m pytest -q tests/test_sql.py
python -m pytest -q tests/test_rag.py
python -m pytest -q tests/test_api.py
python -m pytest -q tests/test_mcp.py tests/test_mcp_client.py
python -m pytest -q tests/test_memory.py tests/test_ui.py
```

PostgreSQL-dependent memory tests may skip unless their test database environment is configured.

## Security and privacy

- SQL generation is a structured SELECT-only workflow; mutations and administrative SQL are rejected.
- The executor validates the actual PostgreSQL AST, approved tables/functions/types, and privacy dimensions.
- Filtered and grouped queries require at least 10 distinct customers.
- The SQL role is checked for superuser, write, schema/database creation, and unrelated-table privileges.
- PII redaction masks common email, CPF/CNPJ, phone, UUID, card-number, postal-code, and structured identifier patterns.
- API request IDs are validated or generated and returned on every response.
- CORS uses explicit origins only; wildcard origins are rejected.
- Conversation memory is restricted to loopback/local clients and may be disabled at runtime.

## Troubleshooting

- **`DB_NAME and DB_USER must be set`**: copy `.env.example` to `.env` and configure database settings.
- **`SQL_DB_USER must name a dedicated read-only PostgreSQL role`**: create and configure the least-privilege role described above.
- **Pinecone dimension or metric mismatch**: recreate the index as 384 dimensions with the `cosine` metric.
- **Groq model/configuration error**: verify `GROQ_API_KEY`, `GROQ_MODEL`, account access, and model availability.
- **Embedding startup failure**: ensure internet access is available for the first Hugging Face model download and that Docker has enough disk space.
- **Kaggle download failure**: authenticate Kaggle or manually place the nine validated Olist CSV files in `data/raw/`.
- **Ready endpoint returns 503**: call `/ready` for dependency status; provider secrets and SQL/Pinecone connectivity are checked separately.
