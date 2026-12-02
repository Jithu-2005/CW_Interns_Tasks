# HR Policy & Leave Assistant

A conversational assistant that answers HR-policy questions **strictly from the company knowledge base (with citations)**, checks leave balances, submits leave requests behind **deterministic validation + explicit confirmation**, and reports request status. It handles multi-intent messages, persists state in PostgreSQL across restarts, and lets users resume previous conversations from the UI.

## Features
- **Grounded Policy Q&A:** Heading-aware markdown chunking + **ChromaDB** vector retrieval with **`Qwen/Qwen3-Embedding-0.6B`** embeddings (plus BM25 fallback) and validated source citations; refuses out-of-KB questions instead of guessing.
- **Multi-Intent & Multi-Turn Flows:** Handles multiple intents in one message (e.g., policy question + balance check + leave application), collects missing slots across turns, and remembers employee identity (by ID like `E101` or full name like `Priya Menon`).
- **Deterministic Leave Rules & Confirmation:** Validates positive whole days, available balance, non-past start dates, duplicate `(employee_id, leave_type, start_date)`, casual leave cap (`<= 3` days), and sick leave `> 2` days → `PENDING_MEDICAL_DOC_REVIEW`. Writes occur only after explicit confirmation matched to the shown summary fingerprint.
- **PostgreSQL Persistence:** Leave requests (`leave_requests`), session/draft state (`sessions`), and chat history (`messages`) survive restarts, with per-employee advisory locks for concurrent submissions.
- **Streamlit Chat UI:** Thin HTTP client with **Confirm / Cancel** action buttons, **New conversation**, and a **Previous conversations** sidebar selector to resume any saved session.
- **Langfuse Observability & Scoring:** Captures per-turn traces (`chat_turn`), spans (`planner`, `rag.answer`, `tool.*`), LLM generations, and automated evaluation scores (`turn_success`, `intent_count`, `leave_submitted`, `turn_latency_ms`, `rag_top_score`, `rag_answerable`, `rag_citation_valid`).

## Architecture
```text
Streamlit UI → FastAPI API → Orchestrator
                               ├─ fast path (bare confirm / cancel, no LLM)
                               ├─ Planner (Groq JSON) → typed intents + slots
                               ├─ read-only tools first: rag.answer, get_balances, get_request/list_requests
                               └─ write flow last: validate_leave → confirmation → submit_leave
                             PostgreSQL: leave_requests · sessions · messages
```
The LLM only classifies intents and drafts policy answers from retrieved excerpts. Date resolution, employee lookup, rule validation, confirmation checks, and database writes are deterministic Python.

## Quick start
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
copy .env.example .env            # set GROQ_API_KEY (+ optional Langfuse keys & DATABASE_URL)
```

Start PostgreSQL (Docker or local PostgreSQL):
```powershell
docker compose up -d --wait
```

Run the API and UI in two terminals:
```powershell
# Terminal 1 — FastAPI backend (docs at http://localhost:8000/docs)
uvicorn app.main:create_app --factory --reload

# Terminal 2 — Streamlit UI (http://localhost:8501)
streamlit run ui/streamlit_app.py
```

Terminal chat without HTTP:
```powershell
python -m scripts.chat_cli [session_id]
```

## Configuration (`.env`)
| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | *(none)* | Required for live LLM responses |
| `GROQ_PLANNER_MODEL` / `GROQ_ANSWER_MODEL` | `openai/gpt-oss-120b` | Models for intent planning and policy Q&A |
| `LLM_TIMEOUT_SECONDS` / `LLM_MAX_RETRIES` | `30` / `2` | LLM timeout and bounded retry count |
| `DATABASE_URL` | `postgresql://hr:hr@localhost:5432/hr_assistant` | PostgreSQL connection string |
| `TEST_DATABASE_URL` | *(falls back to `DATABASE_URL`)* | PostgreSQL connection string for `pytest` |
| `DATABASE_SCHEMA` | `public` | PostgreSQL schema name |
| `API_BASE_URL` | `http://localhost:8000` | Backend URL used by the Streamlit UI |
| `APP_TIMEZONE` | `Asia/Kolkata` | Timezone for relative dates (`today`, `next Monday`) |
| `RETRIEVER_BACKEND` | `chroma` | Vector store (`chroma` with Qwen3 embeddings, or `bm25`) |
| `EMBEDDING_MODEL` | `Qwen/Qwen3-Embedding-0.6B` | SentenceTransformer embedding model for ChromaDB |
| `CHROMA_DIR` | `.chroma` | Persistent ChromaDB directory |
| `CHROMA_MIN_SCORE` | `0.50` | Cosine similarity floor for out-of-KB refusal |
| `ENFORCE_CASUAL_CAP` | `true` | Enforce casual leave max 3 days per request |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST` | *(none)* | Langfuse tracing & scoring (leave empty to disable) |

## API Endpoints
| Method | Path | Description |
|---|---|---|
| `POST` | `/chat` | Process one message (`{"message": "...", "session_id": "..."}`) |
| `GET` | `/leave-requests/{request_id}` | Fetch one stored leave request |
| `GET` | `/sessions` | List recent saved conversations with preview & draft status |
| `GET` | `/sessions/{session_id}/messages?limit=50` | Fetch a session's conversation history |
| `GET` | `/health` | Readiness check (PostgreSQL ping + LLM configuration status) |

## Tools Available to the Agent
| Tool | Python Method | Side Effects |
|---|---|---|
| `rag.answer` | `PolicyAnswerer.answer(question)` | Read-only |
| `get_balances` | `LeaveService.get_balances(employee_id)` | Read-only |
| `validate_leave` | `LeaveService.validate(req, today)` | Read-only |
| `submit_leave` | `LeaveService.submit(req, today)` | Writes `leave_requests` |
| `get_request` / `list_requests` | `LeaveService.get_request(id)` / `list_requests(employee_id)` | Read-only |

## Tests
```powershell
pytest --ignore=tests/live -v   # 97 offline tests (PostgreSQL required; no LLM key needed)
pytest tests/live -v            # 3 live Groq smoke tests (requires GROQ_API_KEY)
pytest -v                       # full suite (100 tests)
```
