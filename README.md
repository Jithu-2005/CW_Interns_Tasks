# HR Policy & Leave Assistant — RAG + Multi-Intent Leave Agent

**Owner:** Jithendra · **Team:** GenAI Engineering · **Role:** AI Backend Engineer
**Stack:** Python 3.11+, Groq LLM (`llama-3.3-70b-versatile`, OpenAI-compatible API), Langfuse (tracing), FastAPI, **Streamlit** (UI), **PostgreSQL** (psycopg 3), BM25 retrieval (no vector DB), pytest
**Doc version:** v3. Streamlit replaces `static/index.html`, PostgreSQL replaces SQLite, and gaps found while re-checking the Task 1 (TripSense_Agent) findings are fixed. See §0.

---

## 0. Lessons applied from the Task 1 review

The Task 1 review scored **7.4 / 10**. Its weakest areas were *Engineering Practices & Code Quality (6.0)* and *Error & Exception Handling (5.5)*. The table below lists each finding and where this project handles it, so the same feedback should not come back.

| # | Task 1 finding | How this project handles it | Where |
|---|---|---|---|
| 1 | **No tool docstrings** | Every tool (and every public class/function the agent calls) has a docstring with purpose, `Args`, `Returns`, `Raises` and side effects. A **test fails if a tool loses its docstring or any module, class or function lacks one.** | every file in `app/`, `ui/`, `scripts/`; `tests/test_docstrings.py` |
| 2 | Tool dispatch could raise unhandled `TypeError` from unfiltered `**kwargs` | No dynamic `spec.func(**kwargs)` dispatch. Every tool is called explicitly with typed arguments. LLM output is parsed by `Plan.from_llm`, which keeps only whitelisted fields and drops unknown intents. | `agent/models.py`, `orchestrator.py` |
| 3 | Only `ToolInputError` was caught; any other tool exception broke the turn | **Per-intent error boundary**: each read-only tool call is wrapped, and the write flow has its own. If one tool fails, it is logged with a traceback, that intent gets a friendly message, and the other intents in the same message still answer. A turn-level catch-all remains as the last line of defence. | `orchestrator._safe`, `orchestrator._run`, `formatter.tool_error` / `write_error` |
| 4 | Unfinished `pending` request lost on topic switch | The leave draft lives in persisted `SessionState` and is only cleared by confirm/cancel. Asking a policy question in between keeps the draft. | `leave_flow.py`, `test_policy_question_while_confirmation_pending_keeps_the_draft` |
| 5 | No alias normalisation (`"hyd"`) | Leave-type aliases **plus** plural/suffix stripping (`"sick leaves"`, `"casual days"`, `"SL"`, `"PTO"`), case-insensitive employee IDs (`e101` → `E101`) and request IDs. | `domain/parsing.py::normalize_leave_type`, `employees.normalize_employee_id` |
| 6 | Graph/LLM built at module import time | Built inside the FastAPI **`lifespan`** hook (database pool closed on shutdown). Importing `app.main` has no side effects. | `app/main.py` |
| 7 | No `try/except` on `POST /chat` | `/chat` has its own `try/except` with structured logging (session, latency, intents) and returns a clean JSON 500 response. A global exception handler is the fallback. | `api/routes.py`, `app/main.py` |
| 8 | No LLM timeout | `LLM_TIMEOUT_SECONDS` (default 30 s) is passed to the client, with bounded retry and backoff. | `llm/client.py`, `.env.example` |
| 9 | Logging only in one module | Named loggers in every layer (`api`, `agent.*`, `domain.leave_service`, `rag.answerer`, `llm.client`). Each tool call logs `tool=<name>`, its inputs and its outcome. | all modules |
| 10 | 1-line README, no `.env.example` | Full `README.md` content is in §4.1 and `.env.example` is in §4. | §4 |
| 11 | `__pycache__/*.pyc` and `debug_parse.py` committed | A stronger `.gitignore` covers `debug_*.py`, `scratch/`, IDE folders, coverage files and Streamlit secrets, and the **pre-push hygiene check** in §10 catches anything that slips through. | `.gitignore`, §10 |
| 12 | Test named "recovers" did not assert recovery | Rejection tests **continue with valid input and assert the record, reply or confirmation that follows**. | `test_leave_flow.py` |
| 13 | No tests for API, LLM fallback or persistence | Added API error-path tests, a history endpoint test, `GroqLLM` retry/give-up tests against a fake SDK client, and persistence, restart, concurrency and UI tests. | `test_api.py`, `test_llm_client.py`, `test_robustness.py` |
| 14 | No conversation-history read endpoint | `GET /sessions/{session_id}/messages`. | `api/routes.py` |

> **Docstring rule for this project:** any function the agent uses as a tool, and any public method on a service or flow class, has a docstring directly below its `def`. The docstring says what the function does, its arguments, its return value, the exceptions it raises, and whether it reads or writes data. Every other module, class and function in `app/`, `ui/` and `scripts/`
> has at least a one-line docstring. `tests/test_docstrings.py` enforces both.

### 0.1 Changes in v3

| Change | Detail |
|---|---|
| UI | `static/index.html` and the `/` route are removed. `ui/streamlit_app.py` calls the FastAPI backend through `ui/api_client.py` |
| Database | PostgreSQL with a connection pool, `docker-compose.yml`, `DATABASE_URL`. SQLite's single-writer lock is replaced by a **per-employee advisory lock**, so concurrent submits cannot overspend a balance |
| Duplicate insert | `ON CONFLICT DO NOTHING`, because a unique violation would abort a PostgreSQL transaction |
| Health | `/health` now checks the database and returns 503 when it is down |

### 0.2 Gaps found in v2 and fixed

| v2 gap | Related finding | Fix |
|---|---|---|
| Many classes and functions (formatter, models, schemas and others) had no docstring; the test checked only listed classes | 1 | Added them; the test now scans all source files |
| `get_request`, `list_requests`, `validate` had no `Raises:` section | 1 | Added and asserted |
| An error in the write flow discarded the read-only answers of the same message | 3 | Separate error boundary |
| Several rejection tests never checked recovery | 12 | Recovery steps added |
| `pytest` could not import `app` (no `pythonpath` in `pytest.ini`) | 13 | `pythonpath = .` |
| After switching employee, "status of my request" showed the previous employee's record; a status lookup also worked with no employee ID | Privacy | Ownership check on every status path |
| README told the reader to paste the diagrams in later | 10 | Diagrams included |
| The client slept once more after its final failed LLM attempt | 8 | Removed |

---

## 1. Project Overview

Build a conversational **HR Policy & Leave Assistant** that answers HR-policy questions strictly from a knowledge base (with citations), checks leave balances, submits leave requests behind **deterministic validation + explicit confirmation**, and reports request status. It must handle **single- and multi-intent** messages across multi-turn conversations, persist leave records in PostgreSQL across restarts, keep sessions isolated, and degrade gracefully when the LLM fails.

### 1.1 Supplied data (`task_data/` → copied into `data/`)

| File | Content |
|---|---|
| `employees.json` | 5 mock employees (E101–E105) with `annual` / `sick` / `casual` balances |
| `policies/leave_policy.md` (HR-POL-001) | Leave types, carry-forward, probation, notice, medical-document rule, validation rules |
| `policies/wfh_policy.md` (HR-POL-002) | Hybrid schedule, extended WFH, working from abroad, stipends, security |
| `policies/holiday_calendar.md` (HR-POL-003) | 2026 holidays, December schedule, optional holidays, comp-off |
| `policies/travel_and_expense_policy.md` (FIN-POL-004) | Travel limits, per diem, receipts, approvals |
| `policies/benefits_and_workplace_policy.md` (HR-POL-005) | Insurance, L&D, referral bonus, IT assets |

### 1.2 Tools the agent can use (all deterministic except policy prose)

| Tool | Python function | Responsibility | Required args | Side effects |
|---|---|---|---|---|
| `rag.answer` | `PolicyAnswerer.answer` | Retrieve policy chunks (BM25) → Groq grounded answer → citations | `question` | none (read-only, 1 LLM call) |
| `get_balances` | `LeaveService.get_balances` | Leave balances per type (allotment − days in active requests) | `employee_id` | none (read-only) |
| `validate_leave` | `LeaveService.validate` | Run business rules on a full **or partial** draft | `employee_id`, `leave_type`, `start_date`, `days` | none (read-only) |
| `submit_leave` | `LeaveService.submit` | Re-validate inside a DB transaction, then insert | all four, after confirmation | **writes** `leave_requests` |
| `get_request` / `list_requests` | `LeaveService.get_request` / `list_requests` | Status of one request / recent requests of an employee | `request_id` or `employee_id` | none (read-only) |

Every tool function has a **docstring** (purpose, `Args`, `Returns`, `Raises`, side effects) directly under its `def`, and `tests/test_docstrings.py` enforces it (see §0, finding 1).

### 1.3 Business rules (enforced in `domain/rules.py`)

| # | Rule | Violation code |
|---|---|---|
| 1 | `days` must be a positive whole number and ≤ available balance of that leave type | `DAYS_NOT_POSITIVE_WHOLE`, `DAYS_EXCEED_BALANCE` |
| 2 | `start_date` must be valid and not in the past | `START_DATE_PAST` |
| 3 | Sick leave **> 2 consecutive days** → `PENDING_MEDICAL_DOC_REVIEW`; every other valid request → `SUBMITTED` | (status, not an error) |
| 4 | Duplicate `(employee_id, leave_type, start_date)` is rejected | `DUPLICATE_REQUEST` |
| 5 | *(from KB, HR-POL-001 §4.3)* Casual leave max 3 days per request — toggle `ENFORCE_CASUAL_CAP` | `CASUAL_CAP_EXCEEDED` |
| 6 | Only annual / sick / casual are processed here | `UNSUPPORTED_LEAVE_TYPE` |

### 1.4 Functional requirements → how we satisfy them

| # | Requirement | Implementation |
|---|---|---|
| FR1 | Policy Q&A strictly from KB, cite source in every answer | `rag/answerer.py` — BM25 retrieval, grounded prompt, citations validated against retrieved chunks |
| FR2 | Refuse (never fabricate) when info is not in the KB | 3 layers: BM25 score floor → prompt `answerable:false` → empty/uncited answers rejected |
| FR3 | Detect multiple intents in one message | `agent/planner.py` — Groq JSON mode returns a **list** of typed intents |
| FR4 | Run read-only/policy intents immediately even if a write intent is incomplete | `orchestrator._run` — read-only loop first, write flow last |
| FR5 | Handle unsupported requests without disrupting valid ones | `unsupported` intent → templated reply, other intents unaffected |
| FR6 | Collect `employee_id`, `leave_type`, `start_date`, `days` across turns | `DraftLeave` + `SessionState` persisted per `session_id`; `ask_missing` only asks for what is absent |
| FR7 | Deterministic rule enforcement before submit | `domain/rules.py` (pure functions) + re-validation inside the write transaction |
| FR8 | Explicit confirmation; changed detail invalidates it; cancel creates nothing | `agent/leave_flow.py` state machine + `fingerprint` of the exact summary shown |
| FR9 | Leave status lookup | `leave_service.get_request / list_requests` |
| NFR | Persistence · session isolation · error handling · logging · tests · Langfuse · documentation | PostgreSQL + UNIQUE constraint + advisory lock · `session_id` keys + per-session lock · per-intent error boundary + turn catch-all + API `try/except` · Streamlit error handling · named loggers in every layer · offline test suite (incl. docstring check) · `observability.py` · README + tool docstrings |

### 1.5 Acceptance scenarios (the definition of done)

| # | User input / scenario | Expected behaviour | Mechanism |
|---|---|---|---|
| 1 | *"What is the sick leave carry-forward rule, and how many sick leaves do I have left?"* | Cited policy answer **and** the sick balance | intents = `policy_question` + `check_balance`; both read-only → run now |
| 2 | *"Can I work from abroad, what are the December holidays, and what is the CEO's salary?"* | Two cited answers; CEO salary explicitly unavailable | 3 × `policy_question`; third gets no valid context → refusal, no fabricated source |
| 3 | *"Check my leave balance and apply for 3 days of sick leave starting next Monday."* | Balance now; validate; `PENDING_MEDICAL_DOC_REVIEW`; ask for confirmation | `check_balance` runs; `apply_leave` → rules → summary → `AWAITING_CONFIRMATION`; no record yet |
| 4 | *"Actually, make it 2 days instead."* → *"Confirm"* | Re-validate (now `SUBMITTED`); record only after confirmation | modification invalidates fingerprint → new summary; `confirm` fast path → `submit_leave` |
| 5 | *"Apply for 50 days of casual leave."* | Rejected deterministically; never enters confirmation | partial-draft validation → `DAYS_EXCEED_BALANCE`; offending field dropped |
| 6 | Restart app → check status of submitted request | Record still retrievable with correct status | PostgreSQL `leave_requests` table; new process, same database |

---

## 2. Architecture & Workflow

### 2.1 High-level flow

```mermaid
flowchart TD
    UI([Streamlit UI]) -->|POST /chat| U([User message + session_id])
    U --> L[(PostgreSQL<br/>load SessionState + history)]
    L --> F{Draft exists and message is<br/>bare confirm or cancel?}
    F -->|yes| P2[Plan built in code<br/>no LLM call]
    F -->|no| P[Planner - Groq JSON mode<br/>message to list of intents + raw slots]
    P --> E[Capture employee_id<br/>LLM value or regex, validated]
    P2 --> E
    E --> R[Read-only intents run NOW<br/>policy_question / check_balance / leave_status / unsupported]
    R --> W[Write flow LAST<br/>apply / modify / confirm / cancel]
    W --> S[(PostgreSQL<br/>save state + messages)]
    S --> OUT([Reply to user])

    R -.policy_question.-> RAG[BM25 retrieve to Groq grounded answer to citations]
    W -.confirm.-> TX[submit_leave<br/>re-validate + INSERT in one transaction]
```

### 2.2 Leave-request state machine

```mermaid
stateDiagram-v2
    [*] --> COLLECTING: apply_leave
    COLLECTING --> COLLECTING: missing fields / rule violation (offending field dropped and re-asked)
    COLLECTING --> AWAITING_CONFIRMATION: all 4 fields present and rules pass
    AWAITING_CONFIRMATION --> COLLECTING: any detail changed (confirmation invalidated, rules re-run)
    AWAITING_CONFIRMATION --> AWAITING_CONFIRMATION: modification that still passes (new summary, new fingerprint)
    AWAITING_CONFIRMATION --> [*]: confirm (record created)
    COLLECTING --> [*]: cancel (no record)
    AWAITING_CONFIRMATION --> [*]: cancel (no record)
```

### 2.3 Component responsibilities

| Component | Input | Output | Notes |
|---|---|---|---|
| `Orchestrator.handle_turn` | `session_id`, message | `TurnResult` | Per-session lock, per-intent error boundary (`_safe`), turn-level catch-all, Langfuse root span `chat_turn` |
| Fast path | message + draft state | `Plan` or `None` | "confirm / yes / cancel / no" handled **without the LLM** (works during an outage) |
| `Planner` | message, session snapshot, last 6 turns, today | `Plan(intents[], employee_id)` | Only place that classifies intent; malformed intents are dropped |
| `PolicyAnswerer` | question | `PolicyAnswer(answerable, text, citations)` | BM25 → grounded Groq call → citation validation |
| Streamlit UI | user text, button clicks | rendered chat | Thin HTTP client; no rules and no database access |
| `LeaveService` | `LeaveInput` | balances / `ValidationResult` / `LeaveRecord` | Only code that reads or writes leave data |
| `LeaveFlow` | `SessionState`, `Intent` | reply text, optional record | Draft merge, partial validation, confirmation fingerprint |
| `formatter` | domain objects | user text | Exact, testable wording for all deterministic replies |

### 2.4 State schema (persisted per `session_id`)

| Key | Type | Purpose |
|---|---|---|
| `employee_id` | `str \| None` | Remembered for the whole session — never asked twice |
| `draft.leave_type / start_date / days` | `str / date / number` | Slots collected across turns |
| `draft.awaiting_confirmation` | `bool` | True only after a full, valid summary was shown |
| `draft.fingerprint` | `str` | SHA-256 of `(employee, type, date, days, status)` that the user actually saw |
| `last_request_id` | `str \| None` | Lets "what's the status of my request?" work without an ID |
| `messages` (table) | rows | Conversation history; the planner reads the last 6 turns |

PostgreSQL tables: `leave_requests` (**UNIQUE** `employee_id, leave_type, start_date`), `sessions`, `messages`.

### 2.5 Scenario trace

| Turn | Session | User says | Planner intents | Draft after | Bot does |
|---|---|---|---|---|---|
| 1 | A | I'm E101 — sick carry-forward rule? sick balance? | `policy_question`, `check_balance` | none | Cited answer + `Sick: 8 day(s) available` |
| 2 | B | Work from abroad? December holidays? CEO salary? | `policy_question` ×3 | none | 2 cited answers + "not available in the HR knowledge base" |
| 3 | C | Check balance and apply 3 days sick next Monday (E101) | `check_balance`, `apply_leave(sick, "next Monday", 3)` | `AWAITING_CONFIRMATION` (PENDING_MEDICAL_DOC_REVIEW) | Balance + summary for **Monday, 07 Dec 2026** + "confirm?" — nothing written |
| 4a | C | Actually, make it 2 days instead | `apply_leave(days=2)` | `AWAITING_CONFIRMATION` (SUBMITTED, new fingerprint) | Re-validated, new summary, asks to confirm again |
| 4b | C | Confirm | *(fast path, no LLM)* `confirm` | none | Record `LR-XXXXXXXX` created, status `SUBMITTED` |
| 5 | D | Apply for 50 days of casual leave (E101) | `apply_leave(casual, null, 50)` | `COLLECTING` (days dropped) | "only 4 are available — nothing submitted"; asks for new days |
| 6 | E *(after restart)* | Status of LR-XXXXXXXX | `leave_status` | none | Reads PostgreSQL → `SUBMITTED` |

### 2.6 Langfuse trace layout (one trace per chat turn, grouped by `session_id`)

```
chat_turn                        (input, output, session_id, intents)
├─ planner
│   └─ generation: planner-llm          (Groq call: model, prompt, tokens, latency)
├─ rag.answer  (one per policy question)
│   └─ generation: policy-answer-llm
├─ tool.get_balances
├─ tool.validate_leave
├─ tool.submit_leave
└─ tool.get_request / tool.list_requests
```
Groq calls are captured automatically through the `langfuse.openai` drop-in client pointed at Groq's base URL. With no keys set, every Langfuse helper is a no-op.

---

## 3. Folder Structure

```
hr-assistant/
├── README.md
├── requirements.txt
├── requirements-dev.txt
├── .env.example
├── .gitignore
├── pytest.ini
├── docker-compose.yml           # local PostgreSQL
├── app/
│   ├── __init__.py
│   ├── main.py                  # FastAPI app factory + lifespan (flushes Langfuse)
│   ├── container.py             # composition root (API, CLI and tests share it)
│   ├── config.py                # Settings dataclass from env
│   ├── logging_setup.py         # one-call logging config
│   ├── observability.py         # Langfuse facade (observe / update_trace / flush, no-op safe)
│   ├── api/
│   │   ├── __init__.py
│   │   ├── routes.py            # /chat, /leave-requests/{id}, /sessions/{id}/messages, /health
│   │   └── schemas.py           # pydantic request/response models (HTTP boundary only)
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── client.py            # GroqLLM (retry, JSON parse, Langfuse drop-in) + LLMError
│   │   └── prompts.py           # planner + answer prompts
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── chunker.py           # heading-aware markdown chunking + citation metadata
│   │   ├── retriever.py         # dependency-free BM25
│   │   └── answerer.py          # grounded answer, citation validation, refusal
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── models.py            # Intent, Plan, DraftLeave, SessionState, TurnResult
│   │   ├── planner.py           # LLM intent decomposition
│   │   ├── orchestrator.py      # per-turn pipeline
│   │   ├── leave_flow.py        # draft / confirm / cancel state machine
│   │   └── formatter.py         # all deterministic user-facing text
│   ├── domain/
│   │   ├── __init__.py
│   │   ├── models.py            # LeaveInput, LeaveRecord, BalanceInfo, status constants
│   │   ├── employees.py         # EmployeeDirectory (employees.json)
│   │   ├── parsing.py           # dates ("next Monday"), days, leave-type normalisation
│   │   ├── rules.py             # pure business rules
│   │   └── leave_service.py     # balance / validate / submit / status tools
│   └── storage/
│       ├── __init__.py
│       ├── db.py                # PostgreSQL pool, schema, read()/tx() helpers
│       ├── leave_repo.py        # SQL for leave_requests
│       └── session_repo.py      # sessions + messages
├── data/
│   ├── employees.json           # supplied
│   └── policies/*.md            # supplied (5 documents)
├── ui/
│   ├── __init__.py
│   ├── api_client.py            # HTTP client for the backend
│   └── streamlit_app.py         # chat UI
├── scripts/chat_cli.py          # terminal chat (no HTTP)
└── tests/
    ├── __init__.py
    ├── helpers.py               # ScriptedLLM + AppTestCase (no API key needed)
    ├── test_rules.py
    ├── test_parsing.py
    ├── test_rag.py
    ├── test_multi_intent.py     # scenarios 1, 2
    ├── test_leave_flow.py       # scenarios 3, 4, 5
    ├── test_robustness.py       # scenario 6, isolation, failures
    ├── test_llm_client.py
    ├── test_api.py              # skipped if fastapi/httpx missing
    ├── test_postgres.py         # concurrency, constraints, rollback
    ├── test_ui.py               # API client + headless Streamlit run
    ├── test_docstrings.py       # fails if anything loses its docstring
    └── live/test_live_groq.py   # optional, real model
```

---

## 4. Setup

Needs Python 3.11+ and PostgreSQL (Docker is the easiest way).

```bash
mkdir hr-assistant && cd hr-assistant
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                  # add GROQ_API_KEY (+ Langfuse keys)
# copy the supplied task_data/employees.json -> data/  and  task_data/policies/*.md -> data/policies/
docker compose up -d --wait                           # PostgreSQL on localhost:5432
uvicorn app.main:create_app --factory --reload        # terminal 1: API at http://localhost:8000  (docs: /docs)
streamlit run ui/streamlit_app.py                     # terminal 2: UI at http://localhost:8501
python -m scripts.chat_cli                            # optional: terminal chat, no HTTP
pytest -v                                             # 91 tests: 88 need no API key, 3 live skip without one
GROQ_API_KEY=... pytest tests/live -v                 # optional: real-model smoke tests
```

Without Docker, create the role and database yourself, then set `DATABASE_URL` and `TEST_DATABASE_URL`:
```sql
CREATE USER hr WITH PASSWORD 'hr';
CREATE DATABASE hr_assistant OWNER hr;
```
Tables are created automatically at start-up. Existing SQLite data is **not** migrated.

### `requirements.txt`
```text
# Runtime
fastapi>=0.115,<1.0
uvicorn[standard]>=0.30,<1.0
pydantic>=2.7,<3.0              # API request/response models only
openai>=1.40,<2.0               # Groq exposes an OpenAI-compatible endpoint
langfuse>=3.2,<4.0              # tracing (optional at runtime: disabled when keys are absent)
psycopg[binary,pool]>=3.2,<4.0  # PostgreSQL driver + connection pool
streamlit>=1.40,<2.0            # chat UI
httpx>=0.27,<1.0                # Streamlit -> API calls (also used by FastAPI TestClient)
python-dotenv>=1.0
python-dateutil>=2.9
tzdata>=2024.1                  # IANA timezones on Windows/slim images
```

### `requirements-dev.txt`
```text
-r requirements.txt
pytest>=8.0
```

### `.env.example`
```bash
# Required for the assistant to answer
GROQ_API_KEY=your-groq-api-key

# Needed only if you want Langfuse traces (your project lists tracing, so keep these for the demo)
LANGFUSE_PUBLIC_KEY=pk-lf-your-public-key
LANGFUSE_SECRET_KEY=sk-lf-your-secret-key
LANGFUSE_HOST=https://cloud.langfuse.com

# The default works with docker-compose.yml; change it if your PostgreSQL differs
DATABASE_URL=postgresql://hr:hr@localhost:5432/hr_assistant
```

### `pytest.ini`
```ini
[pytest]
testpaths = tests
pythonpath = .
addopts = -q
```

### `.gitignore`
```text
# secrets
.env
.env.*
!.env.example

# python build/cache output (Task 1 review: compiled .pyc files were committed)
__pycache__/
*.py[cod]
*.egg-info/
.venv/
venv/

# test / tooling caches
.pytest_cache/
.coverage
htmlcov/
.mypy_cache/
.ruff_cache/

# runtime data
*.log
*.dump
.streamlit/secrets.toml

# local scratch / debug scripts (Task 1 review: debug_parse.py was committed)
debug_*.py
scratch/
*.ipynb_checkpoints/

# editors / OS
.idea/
.vscode/
.DS_Store
Thumbs.db
```

If `.pyc` files were committed before the `.gitignore` existed, `.gitignore` does not remove them. Untrack them once with:
```bash
git ls-files -z '*.pyc' | xargs -0 -r git rm --cached --
git commit -m "chore: stop tracking compiled python files"
```

### `docker-compose.yml`
```yaml
# Local PostgreSQL for development and tests:  docker compose up -d --wait
services:
  postgres:
    image: postgres:16-alpine
    environment:
      POSTGRES_USER: hr
      POSTGRES_PASSWORD: hr          # local development only
      POSTGRES_DB: hr_assistant
    ports:
      - "127.0.0.1:5432:5432"        # not exposed to the network
    volumes:
      - pgdata:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U hr -d hr_assistant"]
      interval: 3s
      timeout: 3s
      retries: 10
volumes:
  pgdata:
```

### 4.1 `README.md` (complete, commit this exact file)
````markdown
# HR Policy & Leave Assistant

A conversational assistant that answers HR-policy questions **only from the company knowledge base (with citations)**,
checks leave balances, submits leave requests behind **deterministic validation + explicit confirmation**,
and reports request status. It handles several requests in one message and keeps context across turns.

## Features
- Policy Q&A with source citations; it refuses instead of guessing when the KB has no answer
- Multi-intent messages ("check my balance and apply for 3 sick days next Monday")
- Leave slots collected across turns; confirmation required before anything is written
- Business rules enforced in code (balance, whole days, no past dates, duplicates, sick > 2 days → medical review)
- PostgreSQL persistence: leave records **and** chat sessions survive restarts
- Streamlit chat UI with Confirm / Cancel buttons
- Langfuse tracing (optional), structured logging, offline test suite

## Architecture
```
Streamlit UI → FastAPI /chat → Orchestrator
                                 ├─ fast path (confirm / cancel, no LLM)
                                 ├─ Planner (Groq JSON) → list of intents
                                 ├─ read-only tools now: rag.answer, get_balances, get_request/list_requests
                                 └─ write flow last: validate_leave → confirmation → submit_leave
                               PostgreSQL: leave_requests · sessions · messages
```
The LLM only *classifies* intents and writes policy prose from retrieved excerpts. Dates, validation, confirmation
and every database write are deterministic Python.

### Message flow
```mermaid
flowchart TD
    UI([Streamlit UI]) -->|POST /chat| U([User message + session_id])
    U --> L[(PostgreSQL<br/>load SessionState + history)]
    L --> F{Draft exists and message is<br/>bare confirm or cancel?}
    F -->|yes| P2[Plan built in code<br/>no LLM call]
    F -->|no| P[Planner - Groq JSON mode<br/>message to list of intents + raw slots]
    P --> E[Capture employee_id<br/>LLM value or regex, validated]
    P2 --> E
    E --> R[Read-only intents run NOW<br/>policy_question / check_balance / leave_status / unsupported]
    R --> W[Write flow LAST<br/>apply / modify / confirm / cancel]
    W --> S[(PostgreSQL<br/>save state + messages)]
    S --> OUT([Reply to user])

    R -.policy_question.-> RAG[BM25 retrieve to Groq grounded answer to citations]
    W -.confirm.-> TX[submit_leave<br/>re-validate + INSERT in one transaction]
```

### Leave-request states
```mermaid
stateDiagram-v2
    [*] --> COLLECTING: apply_leave
    COLLECTING --> COLLECTING: missing fields / rule violation (offending field dropped and re-asked)
    COLLECTING --> AWAITING_CONFIRMATION: all 4 fields present and rules pass
    AWAITING_CONFIRMATION --> COLLECTING: any detail changed (confirmation invalidated, rules re-run)
    AWAITING_CONFIRMATION --> AWAITING_CONFIRMATION: modification that still passes (new summary, new fingerprint)
    AWAITING_CONFIRMATION --> [*]: confirm (record created)
    COLLECTING --> [*]: cancel (no record)
    AWAITING_CONFIRMATION --> [*]: cancel (no record)
```

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                   # set GROQ_API_KEY (Langfuse keys optional)
docker compose up -d --wait                            # PostgreSQL
uvicorn app.main:create_app --factory --reload         # terminal 1: API, docs at http://localhost:8000/docs
streamlit run ui/streamlit_app.py                      # terminal 2: UI at http://localhost:8501
```
Terminal chat without HTTP: `python -m scripts.chat_cli [session_id]`

## Configuration (`.env`)
| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | (none) | Required for live answers |
| `GROQ_PLANNER_MODEL` / `GROQ_ANSWER_MODEL` | `llama-3.3-70b-versatile` | Models for intent planning / policy answers |
| `LLM_TIMEOUT_SECONDS` | `30` | Per-request LLM timeout |
| `LLM_MAX_RETRIES` | `2` | Retries for transient LLM errors (timeouts, 429, 5xx, bad JSON) |
| `DATABASE_URL` | `postgresql://hr:hr@localhost:5432/hr_assistant` | Database holding leave records, sessions and chat history |
| `DATABASE_SCHEMA` | `public` | Schema for the tables |
| `DB_POOL_MAX` | `10` | Maximum pooled connections |
| `DB_CONNECT_TIMEOUT_SECONDS` / `DB_STATEMENT_TIMEOUT_MS` | `10` / `10000` | Connection and statement limits |
| `TEST_DATABASE_URL` | same as the default URL | Database used by `pytest` |
| `API_BASE_URL` | `http://localhost:8000` | Where the Streamlit UI finds the API |
| `UI_REQUEST_TIMEOUT_SECONDS` | `120` | UI request timeout |
| `APP_TIMEZONE` | `Asia/Kolkata` | Used to resolve "today" / "next Monday" |
| `ENFORCE_CASUAL_CAP` | `true` | Casual leave max 3 days per request (HR-POL-001 §4.3) |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST` | (none) | Tracing. Leave empty to disable. |

## API
| Method | Path | Description |
|---|---|---|
| `POST` | `/chat` | `{"message": "...", "session_id": "optional"}` → reply, intents, draft status, created `request_id` |
| `GET` | `/leave-requests/{request_id}` | One leave record (404 if unknown) |
| `GET` | `/sessions/{session_id}/messages?limit=50` | Conversation history of a session |
| `GET` | `/health` | Database check (503 if down) + whether an LLM key is configured |

## Tools available to the agent
| Tool | Function | Side effects |
|---|---|---|
| `rag.answer` | `PolicyAnswerer.answer(question)` | read-only |
| `get_balances` | `LeaveService.get_balances(employee_id)` | read-only |
| `validate_leave` | `LeaveService.validate(req, today)` | read-only |
| `submit_leave` | `LeaveService.submit(req, today)` | writes `leave_requests` |
| `get_request` / `list_requests` | `LeaveService.get_request(id)` / `list_requests(employee_id)` | read-only |

Each tool's docstring documents its arguments, return value and errors.

## Tests
```bash
docker compose up -d --wait                # database tests need PostgreSQL
pytest -v                                  # no API key needed (LLM is scripted)
GROQ_API_KEY=... pytest tests/live -v      # optional smoke tests against real Groq
```

## Persistence & restart
All state lives in PostgreSQL. Restart the API with the same `DATABASE_URL` and `DATABASE_SCHEMA`, and
`GET /leave-requests/<id>` or "I'm E101, what's the status of LR-XXXXXXXX?" returns the stored record. A pending
confirmation also survives. The UI keeps the session ID in the page URL, so a reload resumes the conversation.
`docker compose down` keeps the data; `docker compose down -v` deletes it.

## Known limitations
No authentication: the employee ID is self-declared, `GET /leave-requests/{id}` and the history endpoint are open,
and anyone with a session URL can read that chat. Per-session locks are in-process (run one API worker).
Notice-period, probation and holiday-aware day counting are not enforced. There is no schema migration tool.
````

---

## 5. Source Code

### `app/__init__.py`, `app/api/__init__.py`, `app/agent/__init__.py`, `app/domain/__init__.py`, `app/llm/__init__.py`, `app/rag/__init__.py`, `app/storage/__init__.py`, `scripts/__init__.py`, `tests/__init__.py`, `tests/live/__init__.py`
Empty files.

### 5.1 Configuration, logging, Langfuse
### `app/config.py`
```python
"""Central configuration. Every tunable lives here and is read from the environment (.env)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # python-dotenv is optional; must run BEFORE langfuse reads os.environ
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

ROOT_DIR = Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool) -> bool:
    """Read a boolean environment variable ('1', 'true', 'yes', 'on' are True)."""
    raw = os.getenv(name)
    return default if raw is None else raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_path(name: str, default: Path) -> Path:
    """Read a path environment variable; relative paths are resolved against the project root."""
    raw = os.getenv(name)
    path = Path(raw) if raw else default
    return path if path.is_absolute() else ROOT_DIR / path


@dataclass(frozen=True)
class Settings:
    """Immutable application settings with safe defaults."""

    # --- Groq LLM ---
    groq_api_key: str = field(default="", repr=False)  # secrets never appear in logs
    groq_base_url: str = "https://api.groq.com/openai/v1"
    planner_model: str = "llama-3.3-70b-versatile"
    answer_model: str = "llama-3.3-70b-versatile"
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 2
    # --- Paths ---
    data_dir: Path = ROOT_DIR / "data"
    # --- PostgreSQL ---
    database_url: str = field(default="postgresql://hr:hr@localhost:5432/hr_assistant", repr=False)
    db_schema: str = "public"
    db_pool_max: int = 10
    db_connect_timeout_s: float = 10.0
    db_statement_timeout_ms: int = 10_000
    # --- Behaviour ---
    timezone: str = "Asia/Kolkata"
    retrieval_top_k: int = 4
    retrieval_min_score: float = 2.5  # BM25 floor: below this nothing in the KB is really relevant
    history_window: int = 6
    max_message_chars: int = 2000
    enforce_casual_cap: bool = True  # HR-POL-001 §4.3: max 3 consecutive CL days per request
    casual_cap_days: int = 3
    log_level: str = "INFO"

    @property
    def policies_dir(self) -> Path:
        """Folder holding the policy markdown files."""
        return self.data_dir / "policies"

    @property
    def employees_file(self) -> Path:
        """Path of employees.json."""
        return self.data_dir / "employees.json"

    @classmethod
    def from_env(cls) -> "Settings":
        """Build Settings from environment variables (.env is loaded at import). Unset values keep defaults."""
        return cls(
            groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
            groq_base_url=os.getenv("GROQ_BASE_URL", cls.groq_base_url),
            planner_model=os.getenv("GROQ_PLANNER_MODEL", cls.planner_model),
            answer_model=os.getenv("GROQ_ANSWER_MODEL", cls.answer_model),
            llm_timeout_s=float(os.getenv("LLM_TIMEOUT_SECONDS", cls.llm_timeout_s)),
            llm_max_retries=int(os.getenv("LLM_MAX_RETRIES", cls.llm_max_retries)),
            data_dir=_env_path("DATA_DIR", cls.data_dir),
            database_url=os.getenv("DATABASE_URL", "").strip() or cls().database_url,
            db_schema=os.getenv("DATABASE_SCHEMA", cls.db_schema),
            db_pool_max=int(os.getenv("DB_POOL_MAX", cls.db_pool_max)),
            db_connect_timeout_s=float(os.getenv("DB_CONNECT_TIMEOUT_SECONDS", cls.db_connect_timeout_s)),
            db_statement_timeout_ms=int(os.getenv("DB_STATEMENT_TIMEOUT_MS", cls.db_statement_timeout_ms)),
            timezone=os.getenv("APP_TIMEZONE", cls.timezone),
            retrieval_top_k=int(os.getenv("RETRIEVAL_TOP_K", cls.retrieval_top_k)),
            enforce_casual_cap=_env_bool("ENFORCE_CASUAL_CAP", cls.enforce_casual_cap),
            log_level=os.getenv("LOG_LEVEL", cls.log_level).upper(),
        )
```
### `app/logging_setup.py`
```python
"""One-line logging setup. Routing decisions, tool calls and errors are logged by name:
   agent.orchestrator / agent.planner / domain.leave_service / rag.answerer / llm.client"""
from __future__ import annotations

import logging


def setup_logging(level: str = "INFO") -> None:
    """Configure root logging once (format: time level logger | message). Safe to call repeatedly."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)  # keep third-party noise down
    logging.getLogger("openai").setLevel(logging.WARNING)
```
### `app/observability.py`
```python
"""Langfuse integration behind a tiny facade.

* Keys present + `langfuse` installed -> real tracing (@observe spans, Groq generations).
* Otherwise -> every helper here is a harmless no-op, so the app and the tests never depend on it.

Trace layout produced for every chat turn:
    chat_turn                       (session_id, input, output)
    |- planner                      -> generation "planner-llm" (Groq)
    |- rag.answer (per question)    -> generation "policy-answer-llm" (Groq)
    |- tool.get_balances / tool.validate_leave / tool.submit_leave / tool.get_request ...
"""
from __future__ import annotations

import logging
import os
from typing import Any, Callable

log = logging.getLogger("observability")


def _keys_present() -> bool:
    """True when both Langfuse keys are set and tracing is not switched off."""
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")) and os.getenv(
        "LANGFUSE_ENABLED", "true"
    ).lower() not in {"0", "false", "no"}


ENABLED = False
try:
    if _keys_present():
        from langfuse import get_client, observe  # type: ignore

        ENABLED = True
        log.info("Langfuse tracing enabled")
    else:
        raise ImportError("langfuse keys not configured")
except Exception as exc:  # ImportError or SDK init problems
    log.info("Langfuse tracing disabled (%s)", exc)

    def observe(*dargs: Any, **dkwargs: Any) -> Callable:  # type: ignore[no-redef]
        """No-op stand-in supporting both `@observe` and `@observe(name=...)`."""
        if len(dargs) == 1 and callable(dargs[0]) and not dkwargs:
            return dargs[0]
        return lambda fn: fn

    def get_client() -> None:  # type: ignore[no-redef]
        """No-op stand-in for the Langfuse client."""
        return None


def update_trace(**kwargs: Any) -> None:
    """Attach session_id / input / output / metadata to the current trace."""
    if not ENABLED:
        return
    try:
        get_client().update_current_trace(**kwargs)
    except Exception:  # tracing must never break a request
        log.debug("update_trace failed", exc_info=True)


def update_span(**kwargs: Any) -> None:
    """Attach input / output / metadata to the current span (no-op when tracing is off)."""
    if not ENABLED:
        return
    try:
        get_client().update_current_span(**kwargs)
    except Exception:
        log.debug("update_span failed", exc_info=True)


def flush() -> None:
    """Send buffered events (call on shutdown)."""
    if not ENABLED:
        return
    try:
        get_client().flush()
    except Exception:
        log.debug("flush failed", exc_info=True)
```

### 5.2 LLM layer (Groq)
### `app/llm/client.py`
````python
"""Groq LLM access.

Groq exposes an OpenAI-compatible API, so we use the `openai` SDK pointed at Groq's base URL.
When Langfuse is enabled we import the *Langfuse drop-in* (`langfuse.openai.OpenAI`), which
automatically records every call as a "generation" (model, prompt, output, tokens, latency)
nested under whichever @observe span is active.

Everything above this file depends only on the tiny `LLMClient` protocol, which is what lets
the tests swap in a scripted fake without any network.
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Protocol

from app import observability
from app.config import Settings

log = logging.getLogger("llm.client")

_RETRIABLE = {"APIConnectionError", "APITimeoutError", "RateLimitError", "InternalServerError"}


class LLMError(Exception):
    """Any failure talking to / parsing the model. Callers degrade gracefully on it."""


class LLMClient(Protocol):
    """Minimal interface the agent needs from any LLM (Groq in prod, ScriptedLLM in tests)."""

    def complete_json(self, *, name: str, system: str, user: str, model: str) -> dict:
        """Return the model's reply parsed as a JSON object. Raise LLMError on any failure."""
        ...


class GroqLLM:
    """Groq chat-completions client with JSON mode, a request timeout and bounded retry."""

    def __init__(self, settings: Settings):
        """Keep settings; the SDK client is created on first use."""
        self._s = settings
        self._client = None

    @property
    def configured(self) -> bool:
        """True when an API key is set."""
        return bool(self._s.groq_api_key)

    def _get_client(self):
        """Create (once) and return the OpenAI-compatible Groq client."""
        if self._client is None:
            if not self._s.groq_api_key:
                raise LLMError("GROQ_API_KEY is not set")
            if observability.ENABLED:
                from langfuse.openai import OpenAI  # type: ignore  # traced drop-in
            else:
                from openai import OpenAI  # type: ignore
            self._client = OpenAI(
                api_key=self._s.groq_api_key,
                base_url=self._s.groq_base_url,
                timeout=self._s.llm_timeout_s,
                max_retries=0,  # we do our own bounded retry below
            )
        return self._client

    def complete_json(self, *, name: str, system: str, user: str, model: str) -> dict:
        """Call Groq in JSON mode and return the parsed object.

        Retries (with backoff, at most `llm_max_retries` extra attempts) only on transient
        problems: connection or timeout errors, 429, 5xx, invalid JSON, and Groq's
        `json_validate_failed`. Other errors (e.g. 401 bad key) fail immediately.

        Args:
            name: Logical call name ("planner-llm" / "policy-answer-llm"), used for logs and Langfuse.
            system: System prompt.
            user: User prompt.
            model: Groq model id.

        Returns:
            The JSON object (dict) produced by the model.

        Raises:
            LLMError: Missing API key, or the call still fails after the allowed retries.
        """
        client = self._get_client()
        kwargs = dict(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        if observability.ENABLED:
            kwargs["name"] = name  # shows up as the generation name in Langfuse

        last_exc: Exception | None = None
        for attempt in range(self._s.llm_max_retries + 1):
            try:
                resp = client.chat.completions.create(**kwargs)
                return _parse_json(resp.choices[0].message.content or "")
            except LLMError as exc:  # bad JSON -> one more try is worthwhile
                last_exc = exc
            except Exception as exc:
                last_exc = exc
                cls = type(exc).__name__
                json_glitch = cls == "BadRequestError" and "json_validate_failed" in str(exc)
                if cls not in _RETRIABLE and not json_glitch:
                    break
            log.warning("LLM call %s failed (attempt %d): %s", name, attempt + 1, last_exc)
            if attempt < self._s.llm_max_retries:  # no pointless wait after the last attempt
                time.sleep(min(2**attempt * 0.5, 4))
        log.error("LLM call %s gave up: %s", name, last_exc)
        raise LLMError(f"{name}: {type(last_exc).__name__}") from last_exc


def _parse_json(text: str) -> dict:
    """Parse model output into a dict, tolerating ```json fences. Raises LLMError if it is not a JSON object."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMError("model returned invalid JSON") from exc
    if not isinstance(data, dict):
        raise LLMError("model returned non-object JSON")
    return data
````
### `app/llm/prompts.py`
```python
"""All prompts in one place so they can be reviewed / versioned together."""
from __future__ import annotations

PLANNER_SYSTEM = """You are the intent router for an HR Policy & Leave Assistant.
Read the employee's latest message (plus session context) and return ONLY a JSON object (no prose).

Today is {today} ({weekday}).

JSON schema:
{{
  "employee_id": "E101" | null,            // only if the user states an employee id in THIS message
  "intents": [                              // one entry per distinct request, in the order asked
    {{"type": "policy_question", "question": "<standalone question>"}},
    {{"type": "check_balance"}},
    {{"type": "apply_leave", "leave_type": "<as the user said>" | null,
      "start_date_text": "<date phrase copied verbatim>" | null, "days": <number> | null}},
    {{"type": "leave_status", "request_id": "LR-XXXXXXXX" | null}},
    {{"type": "confirm"}},
    {{"type": "cancel_draft"}},
    {{"type": "unsupported", "text": "<what was asked>"}},
    {{"type": "greeting"}}
  ]
}}

Rules:
1. Split compound messages into separate intents. Each policy_question must be self-contained
   (rewrite pronouns; one question per intent; never mix a balance check into a policy question).
2. policy_question = anything about company policy, holidays, WFH, travel, benefits, or other company
   facts - INCLUDING facts that may not be documented (e.g. someone's salary). A retrieval step
   decides whether the knowledge base can answer; do NOT mark those "unsupported".
3. check_balance = asks how many leave days they have/left, or for their balances.
4. apply_leave = wants to apply for/take leave, OR changes a detail (type, date, days) of the pending
   draft shown in the session context. Fill ONLY fields the user stated in this message; use null for
   anything else. Never guess or reuse values from the draft. Copy date phrases verbatim
   ("next Monday", "7 Dec"). Convert number words to numbers.
5. confirm = the user explicitly agrees to submit the pending draft with NO changes
   ("confirm", "yes go ahead"). If they change anything, emit apply_leave (NOT confirm).
6. cancel_draft = the user abandons the pending leave request ("cancel", "never mind").
7. unsupported = actions outside scope: cancelling/editing an already-submitted request, approving
   leave, payroll, booking travel, raising IT tickets, etc.
8. greeting = hello / what can you do.

Examples:
Message: "What is the sick leave carry-forward rule, and how many sick leaves do I have left?"
{{"employee_id": null, "intents": [{{"type": "policy_question", "question": "What is the sick leave carry-forward rule?"}}, {{"type": "check_balance"}}]}}

Message: "Can I work from abroad, what are the December holidays, and what is the CEO's salary?"
{{"employee_id": null, "intents": [{{"type": "policy_question", "question": "Can I work from abroad?"}}, {{"type": "policy_question", "question": "What are the December holidays?"}}, {{"type": "policy_question", "question": "What is the CEO's salary?"}}]}}

Message: "I'm E101. Check my leave balance and apply for 3 days of sick leave starting next Monday."
{{"employee_id": "E101", "intents": [{{"type": "check_balance"}}, {{"type": "apply_leave", "leave_type": "sick", "start_date_text": "next Monday", "days": 3}}]}}

Message (draft pending confirmation): "Actually, make it 2 days instead."
{{"employee_id": null, "intents": [{{"type": "apply_leave", "leave_type": null, "start_date_text": null, "days": 2}}]}}

Message: "Book me a flight to Delhi and tell me the hotel limit in Mumbai"
{{"employee_id": null, "intents": [{{"type": "unsupported", "text": "Book a flight to Delhi"}}, {{"type": "policy_question", "question": "What is the hotel accommodation limit in Mumbai?"}}]}}
"""

PLANNER_USER = """Session context:
- employee_id known: {employee_id}
- leave draft: {draft}

Recent conversation (oldest first):
{history}

Latest message: {message}

Return the JSON object now."""

ANSWER_SYSTEM = """You answer HR policy questions STRICTLY from the CONTEXT excerpts provided. Return ONLY JSON:
{"answerable": true|false, "answer": "<text>", "source_ids": ["c1", ...]}

Rules:
- Use only facts stated in CONTEXT. No outside knowledge, no guessing, no extrapolation.
- If CONTEXT does not contain what is needed to answer, return {"answerable": false, "answer": "", "source_ids": []}.
- If only part of the question is covered, answer that part and state plainly what is not covered.
- Keep numbers, limits, dates and conditions exact. Be concise (max ~120 words); bullets are fine.
- source_ids must list every excerpt id you relied on."""

ANSWER_USER = """QUESTION: {question}

CONTEXT:
{context}

Return the JSON object now."""
```

### 5.3 Domain layer (deterministic rules and tools)
### `app/domain/models.py`
```python
"""Domain value objects shared by rules, the leave service and storage (no I/O here)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional

SUPPORTED_LEAVE_TYPES = ("annual", "sick", "casual")
STATUS_SUBMITTED = "SUBMITTED"
STATUS_PENDING_MEDICAL = "PENDING_MEDICAL_DOC_REVIEW"
ACTIVE_STATUSES = (STATUS_SUBMITTED, STATUS_PENDING_MEDICAL)  # these consume balance
SICK_MEDICAL_THRESHOLD_DAYS = 2  # "more than 2 consecutive days" -> medical review


@dataclass(frozen=True)
class LeaveInput:
    """A (possibly partial) leave request. Rules only run on the fields that are present."""

    employee_id: Optional[str] = None
    leave_type: Optional[str] = None
    start_date: Optional[date] = None
    days: Optional[float] = None  # float so 2.5 can be *rejected* rather than silently rounded

    @property
    def complete(self) -> bool:
        """True when all four required fields are present."""
        return None not in (self.employee_id, self.leave_type, self.start_date, self.days)


@dataclass(frozen=True)
class LeaveRecord:
    """A stored leave request."""

    request_id: str
    employee_id: str
    leave_type: str
    start_date: date
    days: int
    status: str
    created_at: str

    def to_dict(self) -> dict:
        """Serialise for the API."""
        return {
            "request_id": self.request_id,
            "employee_id": self.employee_id,
            "leave_type": self.leave_type,
            "start_date": self.start_date.isoformat(),
            "days": self.days,
            "status": self.status,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class BalanceInfo:
    """Allotted and used days for one leave type."""

    allotted: int
    in_requests: int  # days already consumed by SUBMITTED / PENDING requests

    @property
    def available(self) -> int:
        """Days still free to request (never negative)."""
        return max(self.allotted - self.in_requests, 0)
```
### `app/domain/employees.py`
```python
"""Read-only employee directory (mock HRIS) loaded once from data/employees.json."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class Employee:
    """One employee and their annual leave allotments."""

    employee_id: str
    name: str
    department: str
    balances: dict  # leave_type -> annual allotment (days)


def normalize_employee_id(raw: str | None) -> Optional[str]:
    """Canonicalise a user-typed employee ID: trims spaces and upper-cases (' e101 ' -> 'E101').

    Args:
        raw: ID as typed by the user or extracted by the LLM. May be None or blank.

    Returns:
        The normalised ID, or None when nothing usable was given.
    """
    return raw.strip().upper() if raw and raw.strip() else None


class EmployeeDirectory:
    """Read-only mock HRIS backed by data/employees.json."""

    def __init__(self, path: Path):
        """Load employees.json once at start-up."""
        rows = json.loads(Path(path).read_text(encoding="utf-8"))
        self._by_id = {
            r["employee_id"].upper(): Employee(r["employee_id"].upper(), r["name"], r["department"], dict(r["balances"]))
            for r in rows
        }

    def get(self, employee_id: str | None) -> Optional[Employee]:
        """Look up an employee by ID (case-insensitive).

        Args:
            employee_id: Raw or normalised employee ID.

        Returns:
            The `Employee`, or None if the ID is blank or unknown. Never raises for bad input.
        """
        key = normalize_employee_id(employee_id)
        return self._by_id.get(key) if key else None
```
### `app/domain/parsing.py`
```python
"""Deterministic normalisation of LLM-extracted slot text.

The LLM only *copies* what the user said ("next Monday", "three", "SL"); this module turns it into
real values. Dates are never computed by the model, so they are reproducible and testable.
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import Optional

from dateutil import parser as dateutil_parser

_WEEKDAYS = {
    "monday": 0, "mon": 0, "tuesday": 1, "tue": 1, "tues": 1, "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thur": 3, "thurs": 3, "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5, "sunday": 6, "sun": 6,
}
_MONTH_RE = re.compile(
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b", re.IGNORECASE
)
_LEAVE_TYPE_ALIASES = {
    "annual": "annual", "annual leave": "annual", "al": "annual", "vacation": "annual", "pto": "annual",
    "sick": "sick", "sick leave": "sick", "sl": "sick", "medical": "sick",
    "casual": "casual", "casual leave": "casual", "cl": "casual",
}
_NUMBER_WORDS = {
    "a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}


_LEAVE_SUFFIX_RE = re.compile(r"\s+(leaves?|days?|offs?)$")


def normalize_leave_type(raw: str | None) -> Optional[str]:
    """Map user wording to a canonical leave type.

    Handles aliases ('SL', 'PTO', 'vacation'), case, extra spaces and plural/suffix forms
    ('Sick Leaves', 'casual days'). This is the alias normalisation that the Task 1 review
    found missing.

    Args:
        raw: Leave type as the user said it (copied by the LLM), e.g. "sick leaves".

    Returns:
        'annual' | 'sick' | 'casual' when recognised. Otherwise the cleaned text (e.g. 'maternity'),
        which `rules.validate` then rejects with UNSUPPORTED_LEAVE_TYPE. None for blank input.
    """
    if not raw or not raw.strip():
        return None
    cleaned = re.sub(r"\s+", " ", raw.strip().lower()).strip(" .")
    if cleaned in _LEAVE_TYPE_ALIASES:
        return _LEAVE_TYPE_ALIASES[cleaned]
    base = _LEAVE_SUFFIX_RE.sub("", cleaned)  # 'sick leaves' -> 'sick', 'casual days' -> 'casual'
    return _LEAVE_TYPE_ALIASES.get(base, base)


def coerce_days(raw) -> Optional[float]:
    """int/float/'3'/'three' -> number. None if it is not a number at all.
    Fractions are returned as-is so the 'whole number' rule can reject them explicitly."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        value = float(raw)
    else:
        text = str(raw).strip().lower()
        try:
            value = float(text)
        except ValueError:
            if text in _NUMBER_WORDS:
                value = float(_NUMBER_WORDS[text])
            else:
                return None
    return int(value) if value.is_integer() else value


def parse_date_text(text: str | None, today: date) -> Optional[date]:
    """Resolve phrases like 'next Monday', 'tomorrow', '2026-12-07', '7 Dec', '07/12/2026'.

    Conventions (documented in the README):
      * 'next <weekday>' / bare '<weekday>' -> first such day strictly AFTER today
      * 'this <weekday>' -> first such day on or after today
      * numeric dates are day-first (India): 07/12/2026 = 7 December
    Returns None when the text cannot be resolved (the assistant then asks again).
    """
    if not text or not text.strip():
        return None
    t = re.sub(r"\s+", " ", text.strip().lower()).rstrip(".,")
    t = re.sub(r"^(on|from|starting on|starting|starts on|start)\s+", "", t)

    if t == "today":
        return today
    if t == "tomorrow":
        return today + timedelta(days=1)
    if t == "day after tomorrow":
        return today + timedelta(days=2)

    m = re.fullmatch(r"(next|this|coming)?\s*([a-z]+)", t)
    if m and m.group(2) in _WEEKDAYS:
        qualifier, target = m.group(1), _WEEKDAYS[m.group(2)]
        delta = (target - today.weekday()) % 7
        if qualifier != "this":
            delta = delta or 7
        return today + timedelta(days=delta)

    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", t):
        try:
            return date.fromisoformat(t)
        except ValueError:
            return None

    m = re.fullmatch(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})", t)
    if m:
        try:
            return date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        except ValueError:
            return None

    if _MONTH_RE.search(t):  # '7 dec', 'december 7th', '7th December 2026'
        try:
            parsed = dateutil_parser.parse(t, dayfirst=True, default=datetime(today.year, 1, 1)).date()
        except (ValueError, OverflowError):
            return None
        if not re.search(r"\b(19|20)\d{2}\b", t) and parsed < today:  # '5 Jan' said in December
            try:
                parsed = parsed.replace(year=parsed.year + 1)
            except ValueError:
                return None
        return parsed
    return None
```
### `app/domain/rules.py`
```python
"""Deterministic business rules. PURE functions: no I/O, no LLM, no clock (today is injected).

Business rules from the task brief:
  1. days: positive whole number, <= available balance for that leave type
  2. start_date: valid and not in the past
  3. sick leave > 2 consecutive days -> PENDING_MEDICAL_DOC_REVIEW, otherwise SUBMITTED
  4. no duplicate (employee, leave_type, start_date)
Plus one rule taken from the KB (HR-POL-001 section 4.3, FAQ Q3): casual leave max 3 days per request.

Rules run on whatever fields are present, so "Apply for 50 days of casual leave" is rejected
immediately - before the assistant even asks for a start date.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional

from app.domain.models import (
    SICK_MEDICAL_THRESHOLD_DAYS,
    STATUS_PENDING_MEDICAL,
    STATUS_SUBMITTED,
    SUPPORTED_LEAVE_TYPES,
    LeaveInput,
)

UNSUPPORTED_LEAVE_TYPE = "UNSUPPORTED_LEAVE_TYPE"
DAYS_NOT_POSITIVE_WHOLE = "DAYS_NOT_POSITIVE_WHOLE"
DAYS_EXCEED_BALANCE = "DAYS_EXCEED_BALANCE"
CASUAL_CAP_EXCEEDED = "CASUAL_CAP_EXCEEDED"
START_DATE_PAST = "START_DATE_PAST"
DUPLICATE_REQUEST = "DUPLICATE_REQUEST"
UNKNOWN_EMPLOYEE = "UNKNOWN_EMPLOYEE"


@dataclass(frozen=True)
class Violation:
    """One broken business rule."""

    code: str
    field: str  # which draft field the user must supply again
    message: str


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating a leave draft."""

    violations: tuple[Violation, ...] = ()
    status: Optional[str] = None  # set only when the request is complete AND valid

    @property
    def ok(self) -> bool:
        """True when no rule was broken."""
        return not self.violations


def validate(
    req: LeaveInput,
    *,
    today: date,
    available: Optional[int],
    duplicate: bool,
    enforce_casual_cap: bool = True,
    casual_cap_days: int = 3,
) -> ValidationResult:
    """Apply every business rule whose inputs are present (pure function: no I/O, no clock).

    Args:
        req: Full or partial leave request. Missing fields are skipped, not treated as errors.
        today: Injected "today" in the app timezone (keeps the rule testable).
        available: Remaining balance for `req.leave_type`, or None if unknown or not applicable.
        duplicate: True if a request with the same (employee, type, start_date) already exists.
        enforce_casual_cap: Whether the KB rule "casual leave max N days per request" applies.
        casual_cap_days: N for the rule above.

    Returns:
        ValidationResult with all violations found. `status` is set
        (SUBMITTED / PENDING_MEDICAL_DOC_REVIEW) only when the request is complete AND valid.
    """
    v: list[Violation] = []
    lt, days = req.leave_type, req.days

    if lt is not None and lt not in SUPPORTED_LEAVE_TYPES:
        v.append(Violation(
            UNSUPPORTED_LEAVE_TYPE, "leave_type",
            f"I can only process annual, sick or casual leave here; '{lt}' leave must be applied for "
            "through the HR portal / People Operations.",
        ))

    days_ok = False
    if days is not None:
        if days <= 0 or float(days) != int(days):
            v.append(Violation(DAYS_NOT_POSITIVE_WHOLE, "days",
                               f"Days must be a positive whole number (you asked for {days:g})."))
        else:
            days_ok = True

    if days_ok and lt in SUPPORTED_LEAVE_TYPES:
        if available is not None and days > available:
            v.append(Violation(
                DAYS_EXCEED_BALANCE, "days",
                f"You requested {int(days)} day(s) of {lt} leave but only {available} are available."))
        elif lt == "casual" and enforce_casual_cap and days > casual_cap_days:
            v.append(Violation(
                CASUAL_CAP_EXCEEDED, "days",
                f"Casual leave is capped at {casual_cap_days} consecutive working days per request "
                "(HR-POL-001 §4.3); please use annual leave for longer absences."))

    if req.start_date is not None and req.start_date < today:
        v.append(Violation(
            START_DATE_PAST, "start_date",
            f"The start date {req.start_date.isoformat()} is in the past. Retroactive leave must be emailed "
            "to hrops@company.internal with manager approval within 7 days."))

    if duplicate:
        v.append(Violation(
            DUPLICATE_REQUEST, "start_date",
            f"A {lt} leave request for {req.employee_id} starting {req.start_date.isoformat()} already exists."))

    status = None
    if req.complete and not v:
        sick_long = lt == "sick" and days > SICK_MEDICAL_THRESHOLD_DAYS
        status = STATUS_PENDING_MEDICAL if sick_long else STATUS_SUBMITTED
    return ValidationResult(tuple(v), status)
```
### `app/domain/leave_service.py`
```python
"""Leave tools: balances, validation, submission, status.  These are the ONLY code paths that
read or write leave data - the LLM never touches the database.

Tool catalogue (each method below carries a full docstring):
    tool.get_balances   -> LeaveService.get_balances(employee_id)          read-only
    tool.validate_leave -> LeaveService.validate(req, today)               read-only
    tool.submit_leave   -> LeaveService.submit(req, today)                 WRITES leave_requests
    tool.get_request    -> LeaveService.get_request(request_id)            read-only
    tool.list_requests  -> LeaveService.list_requests(employee_id, limit)  read-only
"""
from __future__ import annotations

import logging
from datetime import date
from typing import Optional

from app import observability
from app.config import Settings
from app.domain import rules
from app.domain.employees import EmployeeDirectory
from app.domain.models import SUPPORTED_LEAVE_TYPES, BalanceInfo, LeaveInput, LeaveRecord
from app.storage.db import Database
from app.storage.leave_repo import DuplicateLeaveError, LeaveRepository

log = logging.getLogger("domain.leave_service")
observe = observability.observe


class LeaveRejected(Exception):
    """Raised by `submit` when re-validation inside the write transaction fails.

    Attributes:
        result: The ValidationResult whose violations explain the rejection.
    """

    def __init__(self, result: rules.ValidationResult):
        """Keep the validation result and build a readable message from its violations."""
        super().__init__("; ".join(v.message for v in result.violations))
        self.result = result


class LeaveService:
    """Deterministic leave tools used by the agent. Owns all reads and writes of leave data."""

    def __init__(self, db: Database, repo: LeaveRepository, employees: EmployeeDirectory, settings: Settings):
        """Wire the service to its database, repository, employee directory and settings."""
        self.db, self.repo, self.employees, self.settings = db, repo, employees, settings

    # ---- read tools -------------------------------------------------------------------------
    @observe(name="tool.get_balances")
    def get_balances(self, employee_id: str) -> Optional[dict[str, BalanceInfo]]:
        """Tool `get_balances`: current leave balance for each supported leave type.

        Balance = annual allotment from employees.json minus days already used by active
        (SUBMITTED / PENDING_MEDICAL_DOC_REVIEW) requests in PostgreSQL.

        Args:
            employee_id: Employee ID such as "E101" (case-insensitive).

        Returns:
            {"annual": BalanceInfo, "sick": BalanceInfo, "casual": BalanceInfo}, or None if the
            employee does not exist.

        Raises:
            psycopg.Error: On database failure. The orchestrator's per-intent boundary catches it.

        Side effects:
            None (read-only).
        """
        emp = self.employees.get(employee_id)
        if emp is None:
            return None
        with self.db.read() as conn:
            out = {
                lt: BalanceInfo(emp.balances.get(lt, 0), self.repo.committed_days(conn, emp.employee_id, lt))
                for lt in SUPPORTED_LEAVE_TYPES
            }
        log.info("tool=get_balances employee=%s -> %s", emp.employee_id, {k: v.available for k, v in out.items()})
        return out

    @observe(name="tool.get_request")
    def get_request(self, request_id: str) -> Optional[LeaveRecord]:
        """Tool `get_request`: fetch one leave request by its ID.

        Args:
            request_id: ID such as "LR-1A2B3C4D" (case-insensitive).

        Returns:
            The LeaveRecord, or None if no such request exists. Ownership is NOT checked here;
            the orchestrator hides other employees' records.

        Raises:
            psycopg.Error: On database failure.

        Side effects:
            None (read-only).
        """
        with self.db.read() as conn:
            rec = self.repo.get(conn, request_id)
        log.info("tool=get_request id=%s found=%s", request_id, rec is not None)
        return rec

    @observe(name="tool.list_requests")
    def list_requests(self, employee_id: str, limit: int = 5) -> list[LeaveRecord]:
        """Tool `list_requests`: an employee's most recent leave requests, newest first.

        Args:
            employee_id: Employee ID such as "E101" (case-insensitive).
            limit: Maximum number of records to return (default 5).

        Returns:
            A list of LeaveRecord. Empty if the employee has no requests.

        Raises:
            psycopg.Error: On database failure.

        Side effects:
            None (read-only).
        """
        emp_id = (employee_id or "").strip().upper()
        with self.db.read() as conn:
            recs = self.repo.list_for_employee(conn, emp_id, limit)
        log.info("tool=list_requests employee=%s -> %d record(s)", emp_id, len(recs))
        return recs

    # ---- validation / write -----------------------------------------------------------------
    def _evaluate(self, conn, req: LeaveInput, today: date) -> rules.ValidationResult:
        """Gather the facts the rules need (balance, duplicate) on `conn`, then run `rules.validate`.

        Shared by `validate` (read connection) and `submit` (inside the write transaction), so both
        paths apply exactly the same rules.
        """
        emp = self.employees.get(req.employee_id)
        if req.employee_id is not None and emp is None:
            return rules.ValidationResult((rules.Violation(
                rules.UNKNOWN_EMPLOYEE, "employee_id", f"I couldn't find employee '{req.employee_id}'."),))
        available = None
        duplicate = False
        if emp and req.leave_type in SUPPORTED_LEAVE_TYPES:
            used = self.repo.committed_days(conn, emp.employee_id, req.leave_type)
            available = max(emp.balances.get(req.leave_type, 0) - used, 0)
            if req.start_date is not None:
                duplicate = self.repo.exists(conn, emp.employee_id, req.leave_type, req.start_date)
        return rules.validate(
            req, today=today, available=available, duplicate=duplicate,
            enforce_casual_cap=self.settings.enforce_casual_cap, casual_cap_days=self.settings.casual_cap_days,
        )

    @observe(name="tool.validate_leave")
    def validate(self, req: LeaveInput, today: date) -> rules.ValidationResult:
        """Tool `validate_leave`: run all business rules against a full or partial draft.

        Called on every draft change, so "50 days of casual leave" is rejected before the user
        is even asked for a date.

        Args:
            req: Leave draft. Any of employee_id / leave_type / start_date / days may be None.
            today: Current date in the app timezone (injected for testability).

        Returns:
            ValidationResult. `.ok` is False with violations (codes such as DAYS_EXCEED_BALANCE,
            START_DATE_PAST, DUPLICATE_REQUEST, UNKNOWN_EMPLOYEE). `.status` is set only when
            the draft is complete and valid.

        Raises:
            psycopg.Error: On database failure.

        Side effects:
            None (read-only). Nothing is written, even when validation passes.
        """
        with self.db.read() as conn:
            result = self._evaluate(conn, req, today)
        log.info("tool=validate_leave req=%s ok=%s codes=%s status=%s", req, result.ok,
                 [v.code for v in result.violations], result.status)
        return result

    @observe(name="tool.submit_leave")
    def submit(self, req: LeaveInput, today: date) -> LeaveRecord:
        """Tool `submit_leave`: create a leave record. Only called after explicit user confirmation.

        Takes a per-employee advisory lock, then re-runs every rule inside the same transaction, so
        a balance or duplicate check cannot race another writer. The UNIQUE constraint is the final guard.

        Args:
            req: A COMPLETE leave request (all four fields set).
            today: Current date in the app timezone.

        Returns:
            The persisted LeaveRecord (new "LR-XXXXXXXX" id, status SUBMITTED or
            PENDING_MEDICAL_DOC_REVIEW).

        Raises:
            ValueError: If `req` is incomplete (programming error; the flow never does this).
            LeaveRejected: If any rule fails at write time (e.g. balance used up meanwhile, duplicate).
            psycopg.Error: On database failure (the transaction is rolled back).

        Side effects:
            WRITES one row to `leave_requests` on success. Writes nothing on any failure.
        """
        if not req.complete:
            raise ValueError("cannot submit an incomplete leave request")
        with self.db.tx() as conn:
            self.repo.lock_employee(conn, req.employee_id)
            result = self._evaluate(conn, req, today)
            if not result.ok:
                raise LeaveRejected(result)
            try:
                rec = self.repo.insert(
                    conn, employee_id=req.employee_id.upper(), leave_type=req.leave_type,
                    start_date=req.start_date, days=int(req.days), status=result.status)
            except DuplicateLeaveError:  # lost a race against another writer
                raise LeaveRejected(self._evaluate(conn, req, today)) from None
        log.info("tool=submit_leave created %s status=%s", rec.request_id, rec.status)
        return rec
```

### 5.4 Storage layer (PostgreSQL)
### `app/storage/db.py`
```python
"""PostgreSQL access (psycopg 3 + a small connection pool).

Tables (created on start-up inside the configured schema)
  leave_requests : the system of record. UNIQUE(employee_id, leave_type, start_date) makes duplicate
                   prevention race-proof even if two requests slip past the friendly pre-check.
  sessions       : per-conversation state (employee_id, leave draft) as JSONB -> survives restarts.
  messages       : conversation history, keyed by session_id.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

SCHEMA_SQL = (
    """
    CREATE TABLE IF NOT EXISTS leave_requests (
        seq         BIGINT GENERATED ALWAYS AS IDENTITY,
        request_id  TEXT PRIMARY KEY,
        employee_id TEXT NOT NULL,
        leave_type  TEXT NOT NULL,
        start_date  DATE NOT NULL,
        days        INTEGER NOT NULL CHECK (days > 0),
        status      TEXT NOT NULL,
        created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
        UNIQUE (employee_id, leave_type, start_date)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_leave_employee ON leave_requests (employee_id, seq DESC)",
    """
    CREATE TABLE IF NOT EXISTS sessions (
        session_id TEXT PRIMARY KEY,
        state_json JSONB NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS messages (
        id         BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        session_id TEXT NOT NULL,
        role       TEXT NOT NULL,
        content    TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_messages_session ON messages (session_id, id)",
)


class Database:
    """Pooled PostgreSQL wrapper. Creates the schema and tables on start-up (idempotent)."""

    def __init__(self, url: str, *, schema: str = "public", pool_max: int = 10,
                 connect_timeout_s: float = 10.0, statement_timeout_ms: int = 10_000):
        """Open the pool and create any missing tables.

        Args:
            url: libpq URL, e.g. "postgresql://user:password@localhost:5432/hr_assistant".
            schema: PostgreSQL schema that holds the tables (tests use a throw-away one).
            pool_max: Maximum open connections.
            connect_timeout_s: How long to wait for a connection before failing.
            statement_timeout_ms: Server-side limit for any single statement, including lock waits.

        Raises:
            psycopg_pool.PoolTimeout: The server is unreachable or rejects the credentials.
            psycopg.Error: Schema creation failed (e.g. missing privileges).
        """
        self.schema = schema
        self._statement_timeout_ms = statement_timeout_ms
        self._pool = ConnectionPool(
            url,
            min_size=1,
            max_size=pool_max,
            timeout=connect_timeout_s,
            kwargs={"autocommit": True, "row_factory": dict_row},
            configure=self._configure,
            check=ConnectionPool.check_connection,  # replace connections dropped by a DB restart
            open=False,
        )
        try:
            self._pool.open(wait=True, timeout=connect_timeout_s)
            self._create_schema()
        except Exception:
            self._pool.close()
            raise

    def _configure(self, conn: psycopg.Connection) -> None:
        """Set search_path, statement timeout and UTC time zone on every new pooled connection."""
        conn.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(self.schema)))
        conn.execute("SELECT set_config('statement_timeout', %s, false)", (str(self._statement_timeout_ms),))
        conn.execute("SET TIME ZONE 'UTC'")

    def _create_schema(self) -> None:
        """Create schema and tables. An advisory lock stops two starting processes from racing."""
        with self.tx() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f"ddl:{self.schema}",))
            conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(self.schema)))
            for statement in SCHEMA_SQL:
                conn.execute(statement)

    @contextmanager
    def read(self) -> Iterator[psycopg.Connection]:
        """Borrow an autocommit connection for reads. Always returned to the pool, even on error."""
        with self._pool.connection() as conn:
            yield conn

    @contextmanager
    def tx(self) -> Iterator[psycopg.Connection]:
        """Write transaction: COMMIT on success, ROLLBACK on any exception."""
        with self._pool.connection() as conn, conn.transaction():
            yield conn

    def ping(self) -> None:
        """Run `SELECT 1` (used by /health).

        Raises:
            psycopg.Error | psycopg_pool.PoolTimeout: The database is not reachable.
        """
        with self._pool.connection(timeout=3) as conn:
            conn.execute("SELECT 1")

    def close(self) -> None:
        """Close every pooled connection. Safe to call more than once."""
        self._pool.close()
```
### `app/storage/leave_repo.py`
```python
"""SQL for the `leave_requests` table. No business logic: rules live in domain/rules.py."""
from __future__ import annotations

import uuid
from datetime import date
from typing import Optional

import psycopg

from app.domain.models import ACTIVE_STATUSES, LeaveRecord


class DuplicateLeaveError(Exception):
    """The UNIQUE(employee_id, leave_type, start_date) constraint rejected an insert."""


def _row_to_record(row: dict) -> LeaveRecord:
    """Convert a database row to the domain record (timestamp -> ISO 8601 string)."""
    return LeaveRecord(
        request_id=row["request_id"], employee_id=row["employee_id"], leave_type=row["leave_type"],
        start_date=row["start_date"], days=row["days"], status=row["status"],
        created_at=row["created_at"].isoformat(timespec="seconds"),
    )


class LeaveRepository:
    """Pure SQL. Every method receives the connection so the caller controls the transaction."""

    def lock_employee(self, conn: psycopg.Connection, employee_id: str) -> None:
        """Serialise writers for one employee until the current transaction ends.

        PostgreSQL's default isolation (READ COMMITTED) would let two concurrent transactions both
        see the same remaining balance and both insert. This advisory lock prevents that.
        Must be called inside a transaction.
        """
        conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f"leave:{employee_id.upper()}",))

    def insert(self, conn: psycopg.Connection, *, employee_id: str, leave_type: str,
               start_date: date, days: int, status: str) -> LeaveRecord:
        """Insert a new request with a generated 'LR-XXXXXXXX' ID.

        Uses ON CONFLICT DO NOTHING so a duplicate does not leave the transaction in an aborted state.

        Raises:
            DuplicateLeaveError: If the same (employee, type, start_date) already exists.
        """
        request_id = "LR-" + uuid.uuid4().hex[:8].upper()
        row = conn.execute(
            "INSERT INTO leave_requests (request_id, employee_id, leave_type, start_date, days, status) "
            "VALUES (%s,%s,%s,%s,%s,%s) "
            "ON CONFLICT (employee_id, leave_type, start_date) DO NOTHING RETURNING *",
            (request_id, employee_id, leave_type, start_date, days, status),
        ).fetchone()
        if row is None:
            raise DuplicateLeaveError(f"{employee_id} {leave_type} {start_date}")
        return _row_to_record(row)

    def committed_days(self, conn: psycopg.Connection, employee_id: str, leave_type: str) -> int:
        """Total days in active (SUBMITTED / PENDING_MEDICAL_DOC_REVIEW) requests of one type."""
        row = conn.execute(
            "SELECT COALESCE(SUM(days),0) AS d FROM leave_requests "
            "WHERE employee_id=%s AND leave_type=%s AND status = ANY(%s)",
            (employee_id, leave_type, list(ACTIVE_STATUSES)),
        ).fetchone()
        return int(row["d"])

    def exists(self, conn: psycopg.Connection, employee_id: str, leave_type: str, start_date: date) -> bool:
        """True if a request with this (employee, type, start_date) is already stored."""
        return conn.execute(
            "SELECT 1 FROM leave_requests WHERE employee_id=%s AND leave_type=%s AND start_date=%s",
            (employee_id, leave_type, start_date),
        ).fetchone() is not None

    def get(self, conn: psycopg.Connection, request_id: str) -> Optional[LeaveRecord]:
        """One request by ID (case-insensitive), or None."""
        row = conn.execute("SELECT * FROM leave_requests WHERE request_id=%s",
                           (request_id.strip().upper(),)).fetchone()
        return _row_to_record(row) if row else None

    def list_for_employee(self, conn: psycopg.Connection, employee_id: str, limit: int = 5) -> list[LeaveRecord]:
        """Up to `limit` requests of an employee, newest first."""
        rows = conn.execute(
            "SELECT * FROM leave_requests WHERE employee_id=%s ORDER BY seq DESC LIMIT %s",
            (employee_id, limit),
        ).fetchall()
        return [_row_to_record(r) for r in rows]
```
### `app/storage/session_repo.py`
```python
"""Per-session state and chat history (tables `sessions`, `messages`). This is the chat checkpoint store."""
from __future__ import annotations

from typing import Optional

from psycopg.types.json import Jsonb

from app.agent.models import SessionState
from app.storage.db import Database


class SessionRepository:
    """Every row is keyed by session_id - that key IS the isolation boundary."""

    def __init__(self, db: Database):
        """Keep a handle to the pooled database."""
        self.db = db

    def load(self, session_id: str) -> Optional[SessionState]:
        """Restore a session's state (employee_id, leave draft, last request) or None if new."""
        with self.db.read() as conn:
            row = conn.execute("SELECT state_json FROM sessions WHERE session_id=%s", (session_id,)).fetchone()
        return SessionState.from_dict(row["state_json"]) if row else None

    def save(self, state: SessionState) -> None:
        """Upsert the session state (survives restarts)."""
        with self.db.tx() as conn:
            conn.execute(
                "INSERT INTO sessions (session_id, state_json) VALUES (%s,%s) "
                "ON CONFLICT (session_id) DO UPDATE SET state_json = EXCLUDED.state_json, updated_at = now()",
                (state.session_id, Jsonb(state.to_dict())),
            )

    def append_message(self, session_id: str, role: str, content: str) -> None:
        """Append one chat message ('user' | 'assistant') to the session history."""
        with self.db.tx() as conn:
            conn.execute("INSERT INTO messages (session_id, role, content) VALUES (%s,%s,%s)",
                         (session_id, role, content))

    def recent_messages(self, session_id: str, limit: int, *, with_timestamps: bool = False) -> list[dict]:
        """Last `limit` messages of a session, oldest first.

        Args:
            session_id: Conversation key.
            limit: Max messages returned.
            with_timestamps: Include `created_at` (used by the history API; the planner does not need it).

        Returns:
            [{"role": ..., "content": ...(, "created_at": ...)}]. Empty for an unknown session.
        """
        with self.db.read() as conn:
            rows = conn.execute(
                "SELECT role, content, created_at FROM messages WHERE session_id=%s ORDER BY id DESC LIMIT %s",
                (session_id, limit)).fetchall()
        out = []
        for r in reversed(rows):
            item = {"role": r["role"], "content": r["content"]}
            if with_timestamps:
                item["created_at"] = r["created_at"].isoformat(timespec="seconds")
            out.append(item)
        return out
```

### 5.5 RAG layer
### `app/rag/chunker.py`
```python
"""Heading-aware markdown chunking.

Why not fixed-size windows? Policy documents are structured: a rule and its heading belong together
("4.2 Sick Leave"), and FAQ entries are self-contained answers. So we:
  * split on ## / ### headings and keep the heading path as metadata (used for citations),
  * start a new chunk at every FAQ question ("**Q..."),
  * pack small paragraphs together up to MAX_CHARS, keeping tables intact.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

MAX_CHARS = 900


@dataclass(frozen=True)
class Chunk:
    """A heading-scoped piece of one policy document, with citation metadata."""

    chunk_id: str      # e.g. "leave_policy#7"
    source: str        # file name, e.g. "leave_policy.md"
    doc_id: str        # e.g. "HR-POL-001"
    doc_title: str
    heading: str       # e.g. "4. Detailed Rules by Leave Type > 4.2 Sick Leave (SL)"
    text: str

    @property
    def citation(self) -> str:
        """Human-readable source reference shown under an answer."""
        short = " > ".join(self.heading.split(" > ")[-2:]) if self.heading else self.doc_title
        return f"{self.source} ({self.doc_id}) - {short}"


def _clean_heading(line: str) -> str:
    """Remove '#', '*' and backticks from a markdown heading line."""
    return re.sub(r"[*`]", "", line.lstrip("#")).strip()


def chunk_markdown(source: str, markdown: str) -> list[Chunk]:
    """Split one policy document into heading-scoped chunks with citation metadata.

    Args:
        source: File name used in citations, e.g. "leave_policy.md".
        markdown: Raw document text.

    Returns:
        Chunks in document order, ids "<stem>#<n>".
    """
    title_m = re.search(r"^#\s+(.+)$", markdown, re.MULTILINE)
    doc_m = re.search(r"\*\*Document ID:\*\*\s*([A-Za-z0-9-]+)", markdown)
    title = title_m.group(1).strip() if title_m else source
    doc_id = doc_m.group(1) if doc_m else source

    sections: list[tuple[str, list[str]]] = []  # (heading path, lines)
    path: list[str] = [] 
    current: list[str] = []
    heading = "Overview"

    def flush():
        """Store the section collected so far, if it has any text."""
        if any(l.strip() for l in current):
            sections.append((heading, list(current)))

    for line in markdown.splitlines():
        m = re.match(r"^(#{1,3})\s+(.*)", line)
        if m and len(m.group(1)) >= 2:
            flush()
            current = []
            level = len(m.group(1))
            path = path[: level - 2] + [_clean_heading(line)]
            heading = " > ".join(path)
        elif m and len(m.group(1)) == 1:
            continue  # document title, stored separately
        elif line.strip() == "---":
            continue
        else:
            current.append(line)
    flush()

    stem = Path(source).stem
    chunks: list[Chunk] = []
    for heading, lines in sections:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", "\n".join(lines)) if p.strip()]
        buf = ""
        blocks: list[str] = []
        for p in paragraphs:
            starts_new = p.startswith("**Q") or (buf and len(buf) + len(p) > MAX_CHARS)
            if starts_new and buf:
                blocks.append(buf)
                buf = ""
            buf = f"{buf}\n\n{p}" if buf else p
        if buf:
            blocks.append(buf)
        for block in blocks:
            chunks.append(Chunk(f"{stem}#{len(chunks)}", source, doc_id, title, heading, block))
    return chunks


def load_policy_chunks(policies_dir: Path) -> list[Chunk]:
    """Chunk every *.md policy in `policies_dir`.

    Raises:
        FileNotFoundError: If the folder has no policy files (fail fast at start-up, not mid-chat).
    """
    chunks: list[Chunk] = []
    for path in sorted(Path(policies_dir).glob("*.md")):
        chunks.extend(chunk_markdown(path.name, path.read_text(encoding="utf-8")))
    if not chunks:
        raise FileNotFoundError(f"No policy markdown files found in {policies_dir}")
    return chunks
```
### `app/rag/retriever.py`
```python
"""Dependency-free BM25 retriever with light stemming.

Design choice: the corpus is ~35 KB / ~70 chunks of structured policy text. BM25 over
heading-boosted chunks is fast, deterministic, needs no model download, and is trivially testable.
`Retriever` is a small interface - swap in an embedding/Chroma implementation without touching
the agent (see README "Extending").
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from app.rag.chunker import Chunk

_STOP = set(
    "a an the and or of to in on for with is are was were be been do does did can could should would "
    "i me my we our you your it its this that these those what which who how when where why many much "
    "any some from at by as if about me us am has have had not no".split()
)
_SYNONYMS = {"overseas": "abroad international", "pto": "annual leave", "vacation": "annual leave",
             "wfh": "work home", "remote": "work home remote"}


def _stem(tok: str) -> str:
    """Strip one common English suffix (light stemming)."""
    for suf, rep in (("ies", "y"), ("ied", "y"), ("ations", ""), ("ation", ""), ("ings", ""), ("ing", ""),
                     ("es", ""), ("ed", ""), ("ly", ""), ("s", "")):
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            return tok[: -len(suf)] + rep
    return tok


def tokenize(text: str) -> list[str]:
    """Lower-case, expand synonyms, drop stop words and stem `text` into search terms."""
    toks = re.findall(r"[a-z0-9]+", text.lower())
    expanded: list[str] = []
    for t in toks:
        expanded.extend(_SYNONYMS.get(t, t).split())
    return [_stem(t) for t in expanded if t not in _STOP]


@dataclass(frozen=True)
class Hit:
    """One search result: a chunk and its BM25 score."""

    chunk: Chunk
    score: float


class BM25Retriever:
    """In-memory BM25 index over policy chunks (built once at start-up; immutable afterwards)."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.4, b: float = 0.75):
        """Build term frequencies and IDF weights for `chunks`."""
        self.chunks, self.k1, self.b = chunks, k1, b
        # heading words are repeated so a query matching a section title ranks that section first
        self._tf = [Counter(tokenize(f"{c.heading} {c.heading} {c.text}")) for c in chunks]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = sum(self._len) / max(len(chunks), 1)
        df: Counter = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(chunks)
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, top_k: int = 4) -> list[Hit]:
        """Rank chunks by BM25 relevance to `query`.

        Args:
            query: Natural-language question.
            top_k: Max hits returned.

        Returns:
            Hits sorted by score, highest first. Empty list means no chunk shares a term with the query.
        """
        q = tokenize(query)
        hits: list[Hit] = []
        for i, chunk in enumerate(self.chunks):
            score = 0.0
            for t in q:
                f = self._tf[i].get(t, 0)
                if f:
                    denom = f + self.k1 * (1 - self.b + self.b * self._len[i] / self._avg)
                    score += self._idf[t] * f * (self.k1 + 1) / denom
            if score > 0:
                hits.append(Hit(chunk, score))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]  # empty list == nothing in the KB overlaps the query
```
### `app/rag/answerer.py`
```python
"""Grounded policy answering with enforced citations and explicit refusal."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from app import observability
from app.config import Settings
from app.llm import prompts
from app.llm.client import LLMClient
from app.rag.retriever import BM25Retriever

log = logging.getLogger("rag.answerer")
observe = observability.observe


@dataclass
class PolicyAnswer:
    """Result of one policy question: text and citations, or a refusal."""

    question: str
    answerable: bool
    text: str = ""
    citations: list[str] = field(default_factory=list)


class PolicyAnswerer:
    """Grounded HR-policy Q&A over the knowledge base (BM25 retrieval + one Groq call)."""

    def __init__(self, retriever: BM25Retriever, llm: LLMClient, settings: Settings):
        """Keep the retriever, LLM client and settings."""
        self.retriever, self.llm, self.settings = retriever, llm, settings

    @observe(name="rag.answer")
    def answer(self, question: str) -> PolicyAnswer:
        """Tool `rag.answer`: answer one policy question strictly from the KB, with citations.

        Refusal layers (never fabricates):
          1. No chunk scores above `retrieval_min_score` -> refuse WITHOUT calling the LLM.
          2. The LLM returns `answerable: false` or empty text -> refuse.
          3. The LLM cites unknown source ids -> fall back to the top retrieved chunk, so an answer
             is never uncited.

        Args:
            question: One self-contained policy question (the planner splits compound messages).

        Returns:
            PolicyAnswer(question, answerable, text, citations). `citations` look like
            "leave_policy.md (HR-POL-001) - 4.2 Sick Leave (SL)".

        Raises:
            LLMError: If Groq is unreachable or returns invalid JSON after retries. The orchestrator
                turns this into a per-question "try again" message; other intents are unaffected.

        Side effects:
            None (read-only). One LLM call at most.
        """
        hits = [h for h in self.retriever.search(question, self.settings.retrieval_top_k)
                if h.score >= self.settings.retrieval_min_score]
        log.info("tool=rag.answer question=%r hits=%s", question, [(h.chunk.chunk_id, round(h.score, 2)) for h in hits])
        if not hits:  # nothing in the KB even overlaps -> refuse without spending an LLM call
            return PolicyAnswer(question, answerable=False)

        ids = {f"c{i + 1}": h.chunk for i, h in enumerate(hits)}
        context = "\n\n".join(f"[{cid}] ({c.citation})\n{c.text}" for cid, c in ids.items())
        data = self.llm.complete_json(
            name="policy-answer-llm",
            system=prompts.ANSWER_SYSTEM,
            user=prompts.ANSWER_USER.format(question=question, context=context),
            model=self.settings.answer_model,
        )

        text = str(data.get("answer") or "").strip()
        if data.get("answerable") is not True or not text:
            log.info("tool=rag.answer refused (not in KB): %r", question)
            return PolicyAnswer(question, answerable=False)

        cited = [ids[s] for s in data.get("source_ids", []) if isinstance(s, str) and s in ids]
        if not cited:  # model forgot/invented ids: never ship an uncited answer
            log.warning("rag answer had no valid source_ids; falling back to top hit")
            cited = [hits[0].chunk]
        citations = list(dict.fromkeys(c.citation for c in cited))
        log.info("tool=rag.answer answered citations=%s", citations)
        return PolicyAnswer(question, True, text, citations)
```

### 5.6 Agent layer
### `app/agent/models.py`
```python
"""Agent-side data structures (plain dataclasses; (de)serialisable for session persistence)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Optional

from app.domain.models import LeaveInput, LeaveRecord

INTENT_TYPES = {
    "policy_question", "check_balance", "apply_leave", "leave_status",
    "confirm", "cancel_draft", "unsupported", "greeting",
}


@dataclass
class Intent:
    """One thing the user asked for, with the raw values they stated."""

    type: str
    question: Optional[str] = None          # policy_question
    leave_type: Optional[str] = None        # apply_leave (raw text from the user)
    start_date_text: Optional[str] = None   # apply_leave (raw phrase, resolved in code)
    days: Any = None                        # apply_leave (raw)
    request_id: Optional[str] = None        # leave_status
    text: Optional[str] = None              # unsupported


@dataclass
class Plan:
    """All intents found in one message, plus any employee ID stated."""

    intents: list[Intent] = field(default_factory=list)
    employee_id: Optional[str] = None

    @classmethod
    def from_llm(cls, data: dict) -> "Plan":
        """Tolerant parse: unknown intent types / malformed entries are dropped, never trusted."""
        intents: list[Intent] = []
        for raw in data.get("intents") or []:
            if not isinstance(raw, dict) or raw.get("type") not in INTENT_TYPES:
                continue
            str_or_none = lambda v: (v.replace("\x00", "").strip() or None) if isinstance(v, str) else None
            intents.append(Intent(
                type=raw["type"], question=str_or_none(raw.get("question")),
                leave_type=str_or_none(raw.get("leave_type")),
                start_date_text=str_or_none(raw.get("start_date_text")),
                days=raw.get("days"), request_id=str_or_none(raw.get("request_id")),
                text=str_or_none(raw.get("text")),
            ))
        str_id = data.get("employee_id")
        emp = str_id.replace("\x00", "").strip().upper() if isinstance(str_id, str) else ""
        return cls(intents, emp or None)


@dataclass
class DraftLeave:
    """A leave request being collected; nothing here is stored as a leave record."""

    leave_type: Optional[str] = None
    start_date: Optional[date] = None
    days: Optional[float] = None
    awaiting_confirmation: bool = False
    fingerprint: Optional[str] = None  # hash of the exact details the user was shown

    def to_input(self, employee_id: Optional[str]) -> LeaveInput:
        """Combine the draft with the session's employee ID."""
        return LeaveInput(employee_id, self.leave_type, self.start_date, self.days)

    def missing(self, employee_id: Optional[str]) -> list[str]:
        """Names of the required fields that are still empty."""
        have = {"employee_id": employee_id, "leave_type": self.leave_type,
                "start_date": self.start_date, "days": self.days}
        return [k for k, v in have.items() if v is None]

    def is_empty(self) -> bool:
        """True when no leave detail has been collected."""
        return self.leave_type is None and self.start_date is None and self.days is None

    def invalidate_confirmation(self) -> None:
        """Forget any earlier summary so the user must confirm again."""
        self.awaiting_confirmation, self.fingerprint = False, None

    def to_dict(self) -> dict:
        """Serialise to JSON-safe values."""
        return {"leave_type": self.leave_type, "start_date": self.start_date.isoformat() if self.start_date else None,
                "days": self.days, "awaiting_confirmation": self.awaiting_confirmation, "fingerprint": self.fingerprint}

    @classmethod
    def from_dict(cls, d: dict) -> "DraftLeave":
        """Rebuild a draft saved by `to_dict`."""
        return cls(d.get("leave_type"), date.fromisoformat(d["start_date"]) if d.get("start_date") else None,
                   d.get("days"), bool(d.get("awaiting_confirmation")), d.get("fingerprint"))


def fingerprint(req: LeaveInput, status: Optional[str]) -> str:
    """Short SHA-256 of the exact request details and status shown to the user."""
    raw = f"{req.employee_id}|{req.leave_type}|{req.start_date}|{req.days}|{status}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


@dataclass
class SessionState:
    """Everything remembered about one conversation."""

    session_id: str
    employee_id: Optional[str] = None
    draft: Optional[DraftLeave] = None
    last_request_id: Optional[str] = None

    def to_dict(self) -> dict:
        """Serialise to JSON-safe values."""
        return {"session_id": self.session_id, "employee_id": self.employee_id,
                "draft": self.draft.to_dict() if self.draft else None, "last_request_id": self.last_request_id}

    @classmethod
    def from_dict(cls, d: dict) -> "SessionState":
        """Rebuild a state saved by `to_dict`."""
        return cls(d["session_id"], d.get("employee_id"),
                   DraftLeave.from_dict(d["draft"]) if d.get("draft") else None, d.get("last_request_id"))

    @property
    def draft_status(self) -> Optional[str]:
        """'COLLECTING', 'AWAITING_CONFIRMATION' or None."""
        if not self.draft:
            return None
        return "AWAITING_CONFIRMATION" if self.draft.awaiting_confirmation else "COLLECTING"


@dataclass
class TurnResult:
    """Outcome of one chat turn."""

    session_id: str
    reply: str
    intents: list[str]
    draft_status: Optional[str]
    record: Optional[LeaveRecord] = None
```
### `app/agent/planner.py`
```python
"""LLM-based intent decomposition. The planner only *describes* what the user wants as structured
JSON; it never executes anything. All side effects happen in deterministic code afterwards."""
from __future__ import annotations

import json
import logging
from datetime import date

from app import observability
from app.agent.models import Plan, SessionState
from app.config import Settings
from app.llm import prompts
from app.llm.client import LLMClient

log = logging.getLogger("agent.planner")
observe = observability.observe


class Planner:
    """Turns one user message into a list of typed intents (the only LLM-based routing step)."""

    def __init__(self, llm: LLMClient, settings: Settings):
        """Keep the LLM client and settings."""
        self.llm, self.settings = llm, settings

    @observe(name="planner")
    def plan(self, message: str, state: SessionState, history: list[dict], today: date) -> Plan:
        """Classify a message into intents and extract raw slot text.

        Args:
            message: Latest user message (already trimmed and length-capped).
            state: Session snapshot. The known employee_id and pending draft are shown to the model
                so that "make it 2 days" is read as a modification.
            history: Last N messages (oldest first) for pronoun resolution.
            today: Injected date so the model sees the correct weekday.

        Returns:
            Plan(intents, employee_id). Unknown or malformed intents are already dropped by `Plan.from_llm`.

        Raises:
            LLMError: Groq unavailable. The orchestrator replies with `formatter.llm_down()`.
        """
        if state.draft:
            d = state.draft
            draft = json.dumps({
                "leave_type": d.leave_type, "start_date": d.start_date.isoformat() if d.start_date else None,
                "days": d.days, "status": "awaiting user confirmation" if d.awaiting_confirmation else "collecting details",
            })
        else:
            draft = "none"
        hist = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in history) or "(none)"
        data = self.llm.complete_json(
            name="planner-llm",
            system=prompts.PLANNER_SYSTEM.format(today=today.isoformat(), weekday=today.strftime("%A")),
            user=prompts.PLANNER_USER.format(
                employee_id=state.employee_id or "unknown", draft=draft, history=hist, message=message),
            model=self.settings.planner_model,
        )
        plan = Plan.from_llm(data)
        log.info("session=%s routing -> %s", state.session_id, [i.type for i in plan.intents])
        return plan
```
### `app/agent/formatter.py`
```python
"""All user-facing text for deterministic paths. Keeping wording here (not in the LLM) makes
confirmation/rejection messages exact and testable."""
from __future__ import annotations

from typing import Optional

from app.domain.employees import Employee
from app.domain.models import STATUS_PENDING_MEDICAL, BalanceInfo, LeaveInput, LeaveRecord
from app.domain.rules import Violation
from app.rag.answerer import PolicyAnswer

_FIELD_PROMPTS = {
    "employee_id": "your employee ID (e.g. E101)",
    "leave_type": "the leave type (annual, sick or casual)",
    "start_date": "the start date (e.g. 2026-12-07 or 'next Monday')",
    "days": "the number of days",
}
CAPABILITIES = (
    "I can answer questions about HR policies (leave, WFH, holidays, travel, benefits), check your leave "
    "balances, submit leave requests and look up the status of a request."
)


def greeting() -> str:
    """Welcome text listing what the assistant can do."""
    return "Hi! " + CAPABILITIES


def unsupported(text: Optional[str]) -> str:
    """Reply for a request outside the assistant's scope."""
    what = f"“{text}”" if text else "that request"
    return (f"I can't help with {what} - it's outside what I can do. {CAPABILITIES} "
            "For anything else, please use the HR portal or contact People Operations.")


def policy_answer(ans: PolicyAnswer) -> str:
    """A cited policy answer, or the 'not in the knowledge base' refusal."""
    if not ans.answerable:
        return (f"**{ans.question}**\nThis information isn't available in the HR knowledge base, "
                "so I can't answer it.")
    sources = "; ".join(ans.citations)
    return f"**{ans.question}**\n{ans.text}\n_Source: {sources}_"


def policy_llm_failure(question: str) -> str:
    """Reply when the LLM fails while answering one policy question."""
    return (f"**{question}**\nI couldn't reach the language model to answer this right now. "
            "Please try again in a moment.")


def balances(emp: Employee, bal: dict[str, BalanceInfo]) -> str:
    """List an employee's available days per leave type."""
    lines = [f"**Leave balances for {emp.name} ({emp.employee_id})**"]
    for lt, b in bal.items():
        extra = f" ({b.in_requests} day(s) already in submitted requests)" if b.in_requests else ""
        lines.append(f"- {lt.title()}: {b.available} day(s) available{extra}")
    return "\n".join(lines)


def need_employee(for_what: str) -> str:
    """Ask for the employee ID."""
    return f"Please tell me your employee ID (e.g. E101) so I can {for_what}."


def unknown_employee(emp_id: str) -> str:
    """Report an employee ID that does not exist."""
    return f"I couldn't find an employee with ID '{emp_id}'. Please check it and try again."


def ask_missing(missing: list[str], *, employee_already_asked: bool = False) -> str:
    """Ask only for the leave details that are still missing."""
    wanted = [m for m in missing if not (employee_already_asked and m == "employee_id")]
    if not wanted:
        return "Once I have your employee ID, I'll validate your leave request."
    items = [_FIELD_PROMPTS[m] for m in wanted]
    joined = items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]
    return f"To continue with your leave request I still need {joined}."


def rejection(violations: tuple[Violation, ...]) -> str:
    """Explain which rules a request broke."""
    bullets = "\n".join(f"- {v.message}" for v in violations)
    return f"I can't submit this leave request:\n{bullets}\nNothing has been submitted."


def confirmation_summary(emp: Employee, req: LeaveInput, status: str) -> str:
    """The exact summary the user must confirm before anything is written."""
    note = ""
    if status == STATUS_PENDING_MEDICAL:
        note = " - a medical certificate is required for sick leave longer than 2 consecutive days"
    return (
        "Please review your leave request:\n"
        f"- Employee: {emp.employee_id} ({emp.name})\n"
        f"- Leave type: {req.leave_type.title()}\n"
        f"- Start date: {req.start_date.strftime('%A, %d %b %Y')}\n"
        f"- Days: {int(req.days)}\n"
        f"- Resulting status: {status}{note}\n"
        'Reply **"confirm"** to submit, **"cancel"** to discard, or tell me what to change.'
    )


def submitted(rec: LeaveRecord) -> str:
    """Reply after a leave record has been created."""
    extra = (" Please upload a medical certificate when you return to work."
             if rec.status == STATUS_PENDING_MEDICAL else "")
    return (f"Your leave request has been recorded. Request ID: **{rec.request_id}** "
            f"({rec.leave_type} leave, {rec.days} day(s) from {rec.start_date.isoformat()}), "
            f"status **{rec.status}**.{extra}")


def status_line(rec: LeaveRecord) -> str:
    """One request as a bullet line."""
    return (f"- **{rec.request_id}**: {rec.leave_type} leave, {rec.days} day(s) from "
            f"{rec.start_date.isoformat()} - status **{rec.status}**")


def status_one(rec: LeaveRecord) -> str:
    """Status of a single request."""
    return "Leave request status:\n" + status_line(rec)


def status_many(recs: list[LeaveRecord]) -> str:
    """Status of several recent requests."""
    return "Your most recent leave requests:\n" + "\n".join(status_line(r) for r in recs)


def status_none() -> str:
    """No matching request."""
    return "I couldn't find any leave requests matching that."


def nothing_to_confirm() -> str:
    """Confirm was sent with no pending request."""
    return "There's no pending leave request waiting for confirmation."


def cancelled() -> str:
    """A pending draft was discarded."""
    return "Okay, I've discarded the pending leave request. No leave record was created."


def nothing_to_cancel() -> str:
    """Cancel was sent with no pending draft."""
    return ("There's no pending leave request to cancel. (Already-submitted requests can't be cancelled "
            "through this assistant - please use the HR portal.)")


def reconfirm_after_change() -> str:
    """Remind the user that a change voids the earlier confirmation."""
    return "Since the details changed, your earlier confirmation no longer applies - please confirm again."


def llm_down() -> str:
    """Reply when the planner cannot reach the LLM."""
    return ("I'm having trouble reaching my language model right now, so I couldn't interpret that. "
            "Please try again shortly. (If a request is waiting for confirmation, you can still reply "
            '"confirm" or "cancel".)')


def internal_error() -> str:
    """Generic reply for an unexpected failure."""
    return "Sorry, something went wrong on my side. Nothing was submitted. Please try again."


def write_error() -> str:
    """Failure in the apply / confirm / cancel step; read-only answers in the same reply still stand."""
    return ("Sorry, something went wrong while processing your leave request. Please ask for the status "
            "of your requests before trying again, so you don't submit it twice.")


def tool_error(what: str) -> str:
    """Per-intent failure message: only THIS part of the reply failed, other intents still answered."""
    return f"Sorry, something went wrong while trying to {what}. Please try that part again in a moment."
```
### `app/agent/leave_flow.py`
```python
"""The leave-request state machine.

    (no draft) --apply--> COLLECTING --all 4 fields + rules pass--> AWAITING_CONFIRMATION
         ^                    |  ^                                        |
         |   rule violation: offending field is dropped & re-asked        |
         |                    v  |                                        |
         +--cancel / confirmed--(record created)<--"confirm"--------------+
                                         any changed detail => confirmation INVALIDATED, rules re-run

A leave record is only ever written from `confirm()`, and only when the draft is
AWAITING_CONFIRMATION *and* its fingerprint matches what the user was shown.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from typing import Optional

from app.agent import formatter as fmt
from app.agent.models import DraftLeave, Intent, SessionState, fingerprint
from app.domain.employees import EmployeeDirectory
from app.domain.leave_service import LeaveRejected, LeaveService
from app.domain.models import LeaveRecord
from app.domain.parsing import coerce_days, normalize_leave_type, parse_date_text
from app.domain.rules import ValidationResult

log = logging.getLogger("agent.leave_flow")


@dataclass
class DraftUpdate:
    """Reply text and whether the message changed the draft."""

    message: str
    changed: bool  # did this message actually change any draft detail?


class LeaveFlow:
    """Draft -> validate -> confirm -> submit state machine for one session's leave request."""

    def __init__(self, service: LeaveService, employees: EmployeeDirectory):
        """Keep the leave service and employee directory."""
        self.service, self.employees = service, employees

    # -- apply / modify ---------------------------------------------------------------------
    def update_draft(self, state: SessionState, intent: Intent, today: date, *,
                     force_changed: bool = False, employee_already_asked: bool = False) -> DraftUpdate:
        """Merge newly stated slots into the session draft, re-validate, and decide the next prompt.

        Any real change invalidates a pending confirmation. Fields that break a rule are dropped
        and asked for again.

        Args:
            state: Session state. `state.draft` is created or updated IN PLACE.
            intent: apply_leave intent carrying raw leave_type / start_date_text / days (each may be None).
            today: Current date for date parsing and the past-date rule.
            force_changed: Treat the draft as changed even if no slot changed (e.g. employee switched).
            employee_already_asked: Suppress a second "what's your employee ID" in the same reply.

        Returns:
            DraftUpdate(message, changed). `message` is a rejection, a missing-field prompt, or
            the confirmation summary.

        Side effects:
            Mutates `state.draft`. Never writes a leave record.
        """
        draft = state.draft or DraftLeave()
        notes: list[str] = []
        changed = force_changed

        if intent.leave_type:
            new = normalize_leave_type(intent.leave_type)
            if new != draft.leave_type:
                draft.leave_type, changed = new, True
        if intent.start_date_text:
            parsed = parse_date_text(intent.start_date_text, today)
            if parsed is None:
                notes.append(f"I couldn't understand the date “{intent.start_date_text}”. "
                             "Please give it like 2026-12-07 or 'next Monday'.")
            elif parsed != draft.start_date:
                draft.start_date, changed = parsed, True
        if intent.days is not None:
            days = coerce_days(intent.days)
            if days is None:
                notes.append(f"I couldn't understand the number of days “{intent.days}”.")
            elif days != draft.days:
                draft.days, changed = days, True

        state.draft = draft
        if changed:
            draft.invalidate_confirmation()  # any modification voids a previous confirmation prompt
            log.info("session=%s draft changed -> confirmation invalidated", state.session_id)
        msg = self._advance(state, today, notes, employee_already_asked)
        return DraftUpdate(msg, changed)

    def _advance(self, state: SessionState, today: date, notes: list[str], employee_already_asked: bool) -> str:
        """Validate the draft, then return a rejection, a missing-field prompt or the summary."""
        draft = state.draft
        req = draft.to_input(state.employee_id)
        result = self.service.validate(req, today)  # runs every rule whose inputs are present
        parts = list(notes)

        if not result.ok:
            parts.append(fmt.rejection(result.violations))
            self._drop_offending_fields(draft, result)
            draft.invalidate_confirmation()
        missing = draft.missing(state.employee_id)
        if missing:
            draft.invalidate_confirmation()
            parts.append(fmt.ask_missing(missing, employee_already_asked=employee_already_asked))
        elif result.ok:
            draft.awaiting_confirmation = True
            draft.fingerprint = fingerprint(req, result.status)
            parts.append(fmt.confirmation_summary(self.employees.get(state.employee_id), req, result.status))
        return "\n\n".join(parts)

    @staticmethod
    def _drop_offending_fields(draft: DraftLeave, result: ValidationResult) -> None:
        """Clear the draft fields that broke a rule so they are asked again."""
        for v in result.violations:
            if v.field in ("leave_type", "start_date", "days"):
                setattr(draft, v.field, None)

    # -- confirm ----------------------------------------------------------------------------
    def confirm(self, state: SessionState, today: date) -> tuple[str, Optional[LeaveRecord]]:
        """Submit the pending draft. This is the only path that creates a leave record.

        The draft must be AWAITING_CONFIRMATION, must still pass the rules, and its fingerprint must
        match the summary the user saw. Otherwise nothing is written and the user is re-prompted.

        Args:
            state: Session state holding the draft.
            today: Current date.

        Returns:
            (reply_text, record). `record` is None when nothing was written.

        Side effects:
            On success, writes one `leave_requests` row via `LeaveService.submit`, clears the draft
            and sets `state.last_request_id`.
        """
        draft = state.draft
        if draft is None or not draft.awaiting_confirmation:
            return fmt.nothing_to_confirm(), None
        req = draft.to_input(state.employee_id)
        result = self.service.validate(req, today)  # re-validate at the moment of writing
        if not result.ok:
            self._drop_offending_fields(draft, result)
            draft.invalidate_confirmation()
            return fmt.rejection(result.violations), None
        if draft.fingerprint != fingerprint(req, result.status):  # details differ from what user saw
            draft.invalidate_confirmation()
            return self._advance(state, today, [], False), None
        try:
            record = self.service.submit(req, today)
        except LeaveRejected as exc:
            self._drop_offending_fields(draft, exc.result)
            draft.invalidate_confirmation()
            return fmt.rejection(exc.result.violations), None
        state.draft, state.last_request_id = None, record.request_id
        return fmt.submitted(record), record

    # -- cancel -----------------------------------------------------------------------------
    @staticmethod
    def cancel(state: SessionState) -> str:
        """Discard the pending draft (if any). Never touches stored leave records.

        Returns:
            Confirmation text, or a note that there was nothing to cancel.
        """
        if state.draft is None:
            return fmt.nothing_to_cancel()
        state.draft = None
        return fmt.cancelled()
```
### `app/agent/orchestrator.py`
```python
"""One chat turn, end to end.

    load session -> (fast path | LLM planner) -> run READ-ONLY intents now (policy, balance, status)
                 -> run the WRITE flow last (apply / modify / confirm / cancel) -> save -> reply

Why this order: read-only and policy intents never wait on a pending write, and the write flow's
follow-up question ("please confirm") naturally ends the message.
"""
from __future__ import annotations

import logging
import re
import threading
from datetime import date, datetime
from typing import Callable, Optional
from zoneinfo import ZoneInfo

from app import observability
from app.agent import formatter as fmt
from app.agent.leave_flow import LeaveFlow
from app.agent.models import Intent, Plan, SessionState, TurnResult
from app.agent.planner import Planner
from app.config import Settings
from app.domain.employees import EmployeeDirectory, normalize_employee_id
from app.domain.leave_service import LeaveService
from app.domain.models import LeaveRecord
from app.llm.client import LLMError
from app.rag.answerer import PolicyAnswer, PolicyAnswerer
from app.storage.session_repo import SessionRepository

log = logging.getLogger("agent.orchestrator")
observe = observability.observe

_EMP_RE = re.compile(r"\b[eE]\d{3,6}\b")
_REQ_RE = re.compile(r"\bLR-[0-9A-Fa-f]{8}\b", re.IGNORECASE)
# Deterministic fast path: bare confirmations work even when the LLM is down or misreads them.
_CONFIRM_WORDS = {"confirm", "confirmed", "yes", "y", "yes confirm", "yes, confirm", "ok confirm", "go ahead",
                  "yes go ahead", "yes please", "submit", "submit it", "please confirm", "confirm it"}
_CANCEL_WORDS = {"cancel", "cancel it", "no", "n", "never mind", "nevermind", "discard", "stop", "cancel request"}


def _norm(text: str) -> str:
    """Lower-case and keep only letters, commas and spaces (for the confirm/cancel fast path)."""
    return re.sub(r"[^a-z, ]", "", text.lower()).strip(" ,")


class Orchestrator:
    """Runs one chat turn: plan -> read-only tools -> write flow -> persist. Never raises to the caller."""

    def __init__(self, *, planner: Planner, answerer: PolicyAnswerer, leave_service: LeaveService,
                 flow: LeaveFlow, employees: EmployeeDirectory, sessions: SessionRepository,
                 settings: Settings, today_fn: Optional[Callable[[], date]] = None):
        """Wire the collaborators. `today_fn` overrides the clock (tests)."""
        self.planner, self.answerer, self.leave, self.flow = planner, answerer, leave_service, flow
        self.employees, self.sessions, self.settings = employees, sessions, settings
        tz = ZoneInfo(settings.timezone)
        self.today = today_fn or (lambda: datetime.now(tz).date())
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def _lock(self, session_id: str) -> threading.Lock:
        """Return the in-process lock that serialises turns of one session."""
        with self._guard:
            return self._locks.setdefault(session_id, threading.Lock())

    # ---------------------------------------------------------------------------------------
    @observe(name="chat_turn")
    def handle_turn(self, session_id: str, message: str) -> TurnResult:
        """Process one user message for one session and return the reply.

        Error boundaries, innermost first:
          1. per-intent (`_safe` and the write-flow boundary): one failing tool does not hide the others;
          2. turn-level catch-all: unexpected errors become a polite message, never a traceback;
          3. a persistence failure is logged and the reply is still returned.

        Args:
            session_id: Conversation key (isolation boundary).
            message: Raw user text (trimmed and capped at `max_message_chars`).

        Returns:
            TurnResult(session_id, reply, intents, draft_status, record).

        Side effects:
            Loads and saves session state and appends both messages to history. May create a leave
            record (only through a confirmed draft).
        """
        observability.update_trace(session_id=session_id, input=message)
        # PostgreSQL text/JSONB cannot store NUL characters, so strip them before anything is saved.
        message = (message or "").replace("\x00", "").strip()[: self.settings.max_message_chars]
        with self._lock(session_id):  # serialise turns of ONE session; other sessions run in parallel
            try:
                state = self.sessions.load(session_id) or SessionState(session_id)
            except Exception:  # do NOT continue with a blank state: saving it would wipe the real one
                log.exception("session=%s failed to load session state", session_id)
                return TurnResult(session_id, fmt.internal_error(), ["error"], None)
            try:
                result = self._run(state, message)
            except Exception:  # never leak a traceback to the user
                log.exception("session=%s unhandled error", session_id)
                result = TurnResult(session_id, fmt.internal_error(), ["error"], state.draft_status)
            try:
                self.sessions.save(state)
                self.sessions.append_message(session_id, "user", message)
                self.sessions.append_message(session_id, "assistant", result.reply)
            except Exception:
                log.exception("session=%s failed to persist session", session_id)
        observability.update_trace(output=result.reply, metadata={"intents": result.intents})
        return result

    # ---------------------------------------------------------------------------------------
    def _run(self, state: SessionState, message: str) -> TurnResult:
        """Plan the message, run read-only intents, then the write flow, and build the reply."""
        sid, today = state.session_id, self.today()
        if not message:
            return TurnResult(sid, fmt.greeting(), ["greeting"], state.draft_status)

        plan = self._fast_path(state, message)
        if plan is None:
            history = self.sessions.recent_messages(sid, self.settings.history_window)
            try:
                plan = self.planner.plan(message, state, history, today)
            except LLMError:
                log.warning("session=%s planner unavailable", sid)
                return TurnResult(sid, fmt.llm_down(), ["llm_unavailable"], state.draft_status)

        parts: list[str] = []
        employee_changed = self._capture_employee(state, plan, message, parts)
        employee_asked = False

        # 1) read-only / policy intents: execute immediately, in the order the user asked.
        #    Each tool call is wrapped by _safe, so one failure never wipes out the other answers.
        for intent in plan.intents:
            if intent.type == "policy_question" and intent.question:
                text, _ = self._safe(sid, "answer your policy question", self._policy, intent.question)
                parts.append(text)
            elif intent.type == "check_balance":
                text, asked = self._safe(sid, "check your leave balance", self._balance, state)
                parts.append(text)
                employee_asked |= asked
            elif intent.type == "leave_status":
                text, asked = self._safe(sid, "look up your leave request", self._status, state, intent)
                parts.append(text)
                employee_asked |= asked
            elif intent.type == "unsupported":
                parts.append(fmt.unsupported(intent.text))
            elif intent.type == "greeting":
                parts.append(fmt.greeting())

        # 2) write flow (at most one outcome per turn)
        #    It has its own boundary, so a database error here keeps the read-only answers above.
        record = None
        try:
            record = self._write_flow(state, plan, today, employee_changed, employee_asked, parts)
        except Exception:
            log.exception("session=%s write flow failed", sid)
            if employee_changed and state.draft:
                state.draft.invalidate_confirmation()  # never keep a summary made for another employee
            parts.append(fmt.write_error())

        reply = "\n\n".join(p for p in parts if p) or fmt.greeting()
        log.info("session=%s intents=%s draft=%s record=%s", sid, [i.type for i in plan.intents],
                 state.draft_status, record.request_id if record else None)
        return TurnResult(sid, reply, [i.type for i in plan.intents], state.draft_status, record)

    # ---- helpers --------------------------------------------------------------------------
    @staticmethod
    def _safe(session_id: str, what: str, fn: Callable[..., tuple[str, bool]], *args) -> tuple[str, bool]:
        """Per-intent error boundary around one read-only tool call.

        Fix for the Task 1 finding "only ToolInputError was caught". ANY exception from the tool
        is logged with its traceback and becomes a short message for that part of the reply only.

        Args:
            session_id: For log correlation.
            what: Human phrase for the failed action ("check your leave balance").
            fn: Helper returning (reply_text, employee_was_asked).
            *args: Positional arguments for `fn`.

        Returns:
            `fn(*args)` on success, else (formatter.tool_error(what), False).
        """
        try:
            return fn(*args)
        except Exception:
            log.exception("session=%s tool failure while trying to %s", session_id, what)
            return fmt.tool_error(what), False

    def _fast_path(self, state: SessionState, message: str) -> Optional[Plan]:
        """Plan confirm/cancel in code (no LLM) when a draft exists and the message is a bare yes/no."""
        if state.draft is None:
            return None
        word = _norm(message)
        if word in _CANCEL_WORDS:
            return Plan([Intent("cancel_draft")])
        if word in _CONFIRM_WORDS and state.draft.awaiting_confirmation:
            return Plan([Intent("confirm")])
        return None

    def _capture_employee(self, state: SessionState, plan: Plan, message: str, parts: list[str]) -> bool:
        """Remember the employee id for the whole session. Regex backs up the LLM. Returns True if
        the id CHANGED while a draft existed (that is a modification -> confirmation invalidated)."""
        raw = plan.employee_id or (_EMP_RE.search(message).group(0) if _EMP_RE.search(message) else None)
        emp_id = normalize_employee_id(raw)
        if not emp_id:
            return False
        if self.employees.get(emp_id) is None:
            parts.append(fmt.unknown_employee(emp_id))
            return False
        changed = state.employee_id is not None and state.employee_id != emp_id and state.draft is not None
        state.employee_id = emp_id
        return changed

    def _policy(self, question: str) -> tuple[str, bool]:
        """Run tool `rag.answer` and format it. An LLM outage degrades only this question."""
        try:
            ans: PolicyAnswer = self.answerer.answer(question)
        except LLMError:
            return fmt.policy_llm_failure(question), False
        return fmt.policy_answer(ans), False

    def _balance(self, state: SessionState) -> tuple[str, bool]:
        """Run tool `get_balances`. Returns (text, asked_for_employee_id)."""
        if not state.employee_id:
            return fmt.need_employee("check your leave balance"), True
        emp = self.employees.get(state.employee_id)
        return fmt.balances(emp, self.leave.get_balances(emp.employee_id)), False

    def _status(self, state: SessionState, intent: Intent) -> tuple[str, bool]:
        """Run tool `get_request` / `list_requests`.

        Lookup order: explicit ID -> this session's last request -> the employee's recent requests.
        The session must know the employee ID, and another employee's request is never revealed.
        """
        if not state.employee_id:
            return fmt.need_employee("look up your leave request"), True
        rid = intent.request_id and (_REQ_RE.search(intent.request_id) or [None])[0]
        if rid:
            rec = self._own(state, self.leave.get_request(rid))
            return (fmt.status_one(rec) if rec else fmt.status_none()), False
        if state.last_request_id:
            rec = self._own(state, self.leave.get_request(state.last_request_id))
            if rec:  # skipped when the session has since switched to another employee
                return fmt.status_one(rec), False
        recs = self.leave.list_requests(state.employee_id)
        return (fmt.status_many(recs) if recs else fmt.status_none()), False

    @staticmethod
    def _own(state: SessionState, rec: Optional[LeaveRecord]) -> Optional[LeaveRecord]:
        """Return `rec` only if it belongs to the session's current employee, else None."""
        return rec if rec and rec.employee_id == state.employee_id else None

    def _write_flow(self, state, plan, today, employee_changed, employee_asked, parts):
        """Apply at most one write-side outcome (cancel / update draft / confirm). Returns a created record or None."""
        types = {i.type for i in plan.intents}
        applies = [i for i in plan.intents if i.type == "apply_leave"]

        if "cancel_draft" in types and not applies:
            parts.append(self.flow.cancel(state))
            return None

        if applies or (employee_changed and state.draft):
            merged = Intent("apply_leave")  # several apply intents in one message -> last non-null wins
            for i in applies:
                for f in ("leave_type", "start_date_text", "days"):
                    if getattr(i, f) is not None:
                        setattr(merged, f, getattr(i, f))
            upd = self.flow.update_draft(state, merged, today, force_changed=employee_changed,
                                         employee_already_asked=employee_asked)
            if "confirm" in types and not upd.changed and state.draft and state.draft.awaiting_confirmation:
                text, record = self.flow.confirm(state, today)  # "yes, confirm 2 days" with nothing new
                parts.append(text)
                return record
            parts.append(upd.message)
            if "confirm" in types and upd.changed and state.draft and state.draft.awaiting_confirmation:
                parts.append(fmt.reconfirm_after_change())
            return None

        if "confirm" in types:
            text, record = self.flow.confirm(state, today)
            parts.append(text)
            return record
        return None
```

### 5.7 Wiring, API, Streamlit UI, CLI
### `app/container.py`
```python
"""Composition root: builds the object graph once. Used by the API, the CLI and the tests."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Callable, Optional

from app.agent.leave_flow import LeaveFlow
from app.agent.orchestrator import Orchestrator
from app.agent.planner import Planner
from app.config import Settings
from app.domain.employees import EmployeeDirectory
from app.domain.leave_service import LeaveService
from app.llm.client import GroqLLM, LLMClient
from app.rag.answerer import PolicyAnswerer
from app.rag.chunker import load_policy_chunks
from app.rag.retriever import BM25Retriever
from app.storage.db import Database
from app.storage.leave_repo import LeaveRepository
from app.storage.session_repo import SessionRepository


@dataclass
class Container:
    """The built object graph. Call `close()` on shutdown to release database connections."""

    settings: Settings
    db: Database
    leave_service: LeaveService
    orchestrator: Orchestrator
    llm: LLMClient
    sessions: SessionRepository

    def close(self) -> None:
        """Release the PostgreSQL connection pool."""
        self.db.close()


def build_container(settings: Optional[Settings] = None, llm: Optional[LLMClient] = None,
                    today_fn: Optional[Callable[[], date]] = None) -> Container:
    """Build the whole object graph. Called from FastAPI `lifespan`, the CLI and tests (never at import).

    Args:
        settings: Defaults to `Settings.from_env()`.
        llm: Defaults to `GroqLLM`. Tests pass a ScriptedLLM.
        today_fn: Clock override for deterministic tests.

    Raises:
        FileNotFoundError: Missing employees.json or policy files (fail fast at start-up).
        psycopg_pool.PoolTimeout: PostgreSQL is unreachable.
    """
    settings = settings or Settings.from_env()
    llm = llm or GroqLLM(settings)
    # Load files first, so a missing file fails before any database connection is opened.
    employees = EmployeeDirectory(settings.employees_file)
    retriever = BM25Retriever(load_policy_chunks(settings.policies_dir))
    db = Database(settings.database_url, schema=settings.db_schema, pool_max=settings.db_pool_max,
                  connect_timeout_s=settings.db_connect_timeout_s,
                  statement_timeout_ms=settings.db_statement_timeout_ms)
    leave_service = LeaveService(db, LeaveRepository(), employees, settings)
    sessions = SessionRepository(db)
    orchestrator = Orchestrator(
        planner=Planner(llm, settings),
        answerer=PolicyAnswerer(retriever, llm, settings),
        leave_service=leave_service,
        flow=LeaveFlow(leave_service, employees),
        employees=employees,
        sessions=sessions,
        settings=settings,
        today_fn=today_fn,
    )
    return Container(settings, db, leave_service, orchestrator, llm, sessions)
```
### `app/api/schemas.py`
```python
"""Pydantic models for the HTTP boundary only (the core uses plain dataclasses)."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Body of POST /chat."""

    message: str = Field(min_length=1, max_length=2000)
    session_id: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")


class ChatResponse(BaseModel):
    """Response of POST /chat."""

    session_id: str
    reply: str
    intents: list[str]
    draft_status: Optional[str] = None  # COLLECTING | AWAITING_CONFIRMATION | null
    request_id: Optional[str] = None    # set when a leave record was created this turn


class LeaveRequestOut(BaseModel):
    """One stored leave request."""

    request_id: str
    employee_id: str
    leave_type: str
    start_date: str
    days: int
    status: str
    created_at: str


class MessageOut(BaseModel):
    """One chat history message."""

    role: str          # "user" | "assistant"
    content: str
    created_at: str


class HistoryOut(BaseModel):
    """Conversation history of a session."""

    session_id: str
    messages: list[MessageOut]
```
### `app/api/routes.py`
```python
"""HTTP routes. Each handler has its own try/except and structured log line (Task 1 review fix);
the global handler in main.py is only a last resort."""
from __future__ import annotations

import logging
import time
import uuid

from fastapi import APIRouter, HTTPException, Path, Query, Request
from fastapi.responses import JSONResponse

from app.api.schemas import ChatRequest, ChatResponse, HistoryOut, LeaveRequestOut, MessageOut

log = logging.getLogger("api")
router = APIRouter()

_SESSION_ID = Path(pattern=r"^[A-Za-z0-9_-]{1,64}$")


@router.get("/health")
def health(request: Request):
    """Readiness probe: checks PostgreSQL and reports whether an LLM key is configured.

    Returns:
        200 {"status": "ok", ...} when the database answers, otherwise 503 {"status": "degraded", ...}.
        `llm_configured` is False when GROQ_API_KEY is missing (the app still starts).
    """
    c = request.app.state.container
    body = {"status": "ok", "database": "ok", "llm_configured": bool(getattr(c.llm, "configured", True))}
    try:
        c.db.ping()
    except Exception:
        log.exception("GET /health database check failed")
        body.update(status="degraded", database="unavailable")
        return JSONResponse(body, status_code=503)
    return body


@router.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request) -> ChatResponse:
    """Send one message to the assistant.

    Sync handler on purpose: FastAPI runs it in a worker thread, and the core does blocking I/O.
    A new session_id is generated when the client sends none.

    Returns:
        ChatResponse with the reply, the detected intents, the draft status and any created request_id.

    Raises:
        HTTPException(500): Unexpected failure. Logged with traceback; the client gets a clean JSON error.
    """
    session_id = body.session_id or uuid.uuid4().hex
    started = time.perf_counter()
    try:
        result = request.app.state.container.orchestrator.handle_turn(session_id, body.message)
    except Exception:
        log.exception("POST /chat failed session=%s", session_id)
        raise HTTPException(status_code=500, detail="The assistant hit an internal error. Please retry.") from None
    log.info("POST /chat session=%s intents=%s draft=%s request_id=%s latency_ms=%d",
             session_id, result.intents, result.draft_status,
             result.record.request_id if result.record else None, (time.perf_counter() - started) * 1000)
    return ChatResponse(
        session_id=result.session_id, reply=result.reply, intents=result.intents,
        draft_status=result.draft_status, request_id=result.record.request_id if result.record else None,
    )


@router.get("/leave-requests/{request_id}", response_model=LeaveRequestOut)
def get_leave_request(request_id: str, request: Request) -> LeaveRequestOut:
    """Fetch one stored leave request (works across restarts).

    Raises:
        HTTPException(404): Unknown request_id.
        HTTPException(500): Database failure (logged).
    """
    try:
        rec = request.app.state.container.leave_service.get_request(request_id)
    except Exception:
        log.exception("GET /leave-requests/%s failed", request_id)
        raise HTTPException(status_code=500, detail="Could not read the leave request.") from None
    if rec is None:
        raise HTTPException(status_code=404, detail="Leave request not found")
    return LeaveRequestOut(**rec.to_dict())


@router.get("/sessions/{session_id}/messages", response_model=HistoryOut)
def get_history(request: Request, session_id: str = _SESSION_ID,
                limit: int = Query(50, ge=1, le=500)) -> HistoryOut:
    """Read a session's conversation history, oldest first (the chat checkpoint).

    Args:
        session_id: Conversation key.
        limit: Max messages (1-500, default 50).

    Returns:
        HistoryOut. `messages` is empty for an unknown session (not a 404, so clients can poll new sessions).

    Raises:
        HTTPException(500): Database failure (logged).
    """
    try:
        rows = request.app.state.container.sessions.recent_messages(session_id, limit, with_timestamps=True)
    except Exception:
        log.exception("GET /sessions/%s/messages failed", session_id)
        raise HTTPException(status_code=500, detail="Could not read the conversation history.") from None
    return HistoryOut(session_id=session_id, messages=[MessageOut(**r) for r in rows])
```
### `app/main.py`
```python
"""FastAPI entrypoint.   uvicorn app.main:create_app --factory --reload"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from app import observability
from app.api.routes import router
from app.config import Settings
from app.container import build_container
from app.llm.client import LLMClient
from app.logging_setup import setup_logging

log = logging.getLogger("app")


def create_app(settings: Optional[Settings] = None, llm: Optional[LLMClient] = None) -> FastAPI:
    """App factory (`uvicorn app.main:create_app --factory`).

    Importing this module has NO side effects. The container (database pool, KB index, LLM client) is built in
    the `lifespan` startup hook and Langfuse is flushed on shutdown. Task 1 built the graph at import
    time, which the review flagged.

    Args:
        settings: Override configuration (tests). Defaults to environment / .env.
        llm: Override the LLM client (tests inject ScriptedLLM).
    """
    settings = settings or Settings.from_env()
    setup_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """Startup: build dependencies once. Shutdown: flush traces and close the database pool."""
        app.state.container = build_container(settings, llm)
        log.info("HR assistant ready (langfuse=%s)", observability.ENABLED)
        try:
            yield
        finally:
            observability.flush()  # ship any buffered traces before exit
            app.state.container.close()

    app = FastAPI(title="HR Policy & Leave Assistant", version="1.0.0", lifespan=lifespan)
    app.include_router(router)

    @app.exception_handler(Exception)
    async def unhandled(_request, exc: Exception):
        """Last-resort guard: log the error and return JSON, never a raw traceback."""
        log.exception("unhandled API error")
        return JSONResponse({"detail": "Internal server error"}, status_code=500)

    return app
```
`ui/__init__.py` is an empty file.

### `ui/api_client.py`
```python
"""HTTP client the Streamlit UI uses to talk to the FastAPI backend (no Streamlit import, so it is testable)."""
from __future__ import annotations

import logging
from typing import Optional

import httpx

log = logging.getLogger("ui.api_client")


class ApiError(Exception):
    """A request to the backend failed. The message is safe to show to the user."""


class ApiClient:
    """Thin wrapper over the backend endpoints. The UI never touches the database or the LLM directly."""

    def __init__(self, base_url: str, timeout_s: float = 120.0,
                 transport: Optional[httpx.BaseTransport] = None):
        """Create the client.

        Args:
            base_url: Backend address, e.g. "http://localhost:8000".
            timeout_s: Request timeout. One chat turn can include several LLM calls with retries.
            transport: Optional httpx transport (tests pass a MockTransport).
        """
        self._http = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s, transport=transport)

    def _request(self, method: str, url: str, **kwargs) -> dict:
        """Send one request and return the JSON object, converting every failure into ApiError."""
        try:
            response = self._http.request(method, url, **kwargs)
            response.raise_for_status()
            return response.json()
        except httpx.TimeoutException as exc:
            log.warning("%s %s timed out", method, url)
            raise ApiError("The assistant took too long to reply. Your request may still have been "
                           "processed, so check its status before sending it again.") from exc
        except httpx.HTTPStatusError as exc:
            log.warning("%s %s -> HTTP %s", method, url, exc.response.status_code)
            raise ApiError(f"The server returned an error (HTTP {exc.response.status_code}).") from exc
        except (httpx.HTTPError, ValueError) as exc:  # connection refused, bad JSON, ...
            log.warning("%s %s failed: %s", method, url, exc)
            raise ApiError("Can't reach the HR assistant API. Is the backend running?") from exc

    def chat(self, session_id: str, message: str) -> dict:
        """Send one chat message (POST /chat).

        Args:
            session_id: Conversation key.
            message: User text.

        Returns:
            {"session_id", "reply", "intents", "draft_status", "request_id"}.

        Raises:
            ApiError: The backend is unreachable, timed out or returned an error.
        """
        return self._request("POST", "/chat", json={"session_id": session_id, "message": message})

    def history(self, session_id: str, limit: int = 100) -> list[dict]:
        """Read a conversation (GET /sessions/{session_id}/messages), oldest first.

        Args:
            session_id: Conversation key.
            limit: Maximum number of messages.

        Returns:
            A list of {"role", "content", "created_at"}.

        Raises:
            ApiError: The backend is unreachable, timed out or returned an error.
        """
        return self._request("GET", f"/sessions/{session_id}/messages", params={"limit": limit})["messages"]
```
### `ui/streamlit_app.py`
```python
"""Streamlit chat UI:  streamlit run ui/streamlit_app.py   (start the FastAPI backend first).

The UI is a thin client: all rules, confirmation checks and database writes stay in the backend.
"""
from __future__ import annotations

import os
import re
import sys
import uuid
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # `streamlit run` only adds ui/

from ui.api_client import ApiClient, ApiError  # noqa: E402

try:  # read API_BASE_URL from .env when python-dotenv is available
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
UI_TIMEOUT_S = float(os.getenv("UI_REQUEST_TIMEOUT_SECONDS", "120"))
_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@st.cache_resource
def get_client() -> ApiClient:
    """Return one shared HTTP client per Streamlit server process."""
    return ApiClient(API_BASE_URL, UI_TIMEOUT_S)


def to_markdown(text: str) -> str:
    """Keep the backend's line breaks and stop '$' amounts being rendered as LaTeX."""
    return text.replace("$", "\\$").replace("\n", "  \n")


def new_session_id() -> str:
    """Return a random, hard-to-guess conversation key."""
    return uuid.uuid4().hex


def init_state() -> None:
    """Pick the session ID (kept in the URL, so a page reload resumes it) and load its history once."""
    if "session_id" not in st.session_state:
        from_url = st.query_params.get("session_id", "")
        st.session_state.session_id = from_url if _SESSION_RE.match(from_url) else new_session_id()
        st.session_state.messages = None  # not loaded yet
        st.session_state.draft_status = None
    st.query_params["session_id"] = st.session_state.session_id
    if st.session_state.messages is None:
        try:
            st.session_state.messages = get_client().history(st.session_state.session_id)
        except ApiError as exc:
            st.error(str(exc))  # stays None, so the next rerun tries again


def reset_session() -> None:
    """Button callback: start a new, empty conversation."""
    st.session_state.session_id = new_session_id()
    st.session_state.messages = []
    st.session_state.draft_status = None


def queue_reply(text: str) -> None:
    """Button callback: send `text` ('confirm' / 'cancel') on the next rerun."""
    st.session_state.quick_reply = text


def send(message: str) -> None:
    """Send one message to the backend and record both sides of the exchange."""
    if st.session_state.messages is None:
        st.session_state.messages = []
    st.session_state.messages.append({"role": "user", "content": message})
    try:
        with st.spinner("Thinking..."):
            data = get_client().chat(st.session_state.session_id, message)
    except ApiError as exc:
        st.session_state.messages.append({"role": "assistant", "content": f"⚠️ {exc}"})
        return
    st.session_state.messages.append({"role": "assistant", "content": data["reply"]})
    st.session_state.draft_status = data.get("draft_status")


def main() -> None:
    """Render the page: sidebar, history, chat input and the confirm / cancel buttons."""
    st.set_page_config(page_title="HR Policy & Leave Assistant", page_icon="🗂️")
    st.title("HR Policy & Leave Assistant")
    init_state()

    with st.sidebar:
        st.button("New conversation", on_click=reset_session)
        st.caption(f"Session: `{st.session_state.session_id}`")
        st.markdown("**Try**\n- I'm E101. What is my leave balance?\n"
                    "- What are the December holidays?\n- Apply 2 sick days next Monday")

    prompt = st.chat_input("Ask about policies, balances, or apply for leave...", max_chars=2000)
    clicked = st.session_state.pop("quick_reply", None)  # set by the buttons below
    message = (clicked or prompt or "").strip()
    if message:
        send(message)

    for item in st.session_state.messages or []:
        with st.chat_message(item["role"]):
            st.markdown(to_markdown(item["content"]))

    if st.session_state.draft_status == "AWAITING_CONFIRMATION":
        left, right = st.columns(2)
        left.button("Confirm", type="primary", on_click=queue_reply, args=("confirm",))
        right.button("Cancel", on_click=queue_reply, args=("cancel",))


main()
```
### `scripts/chat_cli.py`
```python
"""Terminal chat for quick manual testing (no HTTP):  python -m scripts.chat_cli [session_id]"""
import sys
import uuid

from app import observability
from app.config import Settings
from app.container import build_container
from app.logging_setup import setup_logging

if __name__ == "__main__":
    settings = Settings.from_env()
    setup_logging("WARNING")
    container = build_container(settings)
    orch = container.orchestrator
    sid = sys.argv[1] if len(sys.argv) > 1 else uuid.uuid4().hex
    print(f"session={sid}  (Ctrl-C to quit)")
    try:
        while True:
            print("\nbot>", orch.handle_turn(sid, input("you> ")).reply)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        observability.flush()
        container.close()
```

---

## 6. Tests

Tests inject a **`ScriptedLLM`** in place of Groq, so they are fast, free and deterministic. Database tests use a real PostgreSQL server (`docker compose up -d --wait`); each creates its own schema and drops it afterwards, so your data is untouched. An unexpected LLM call raises a `BaseException` subclass so the orchestrator's catch-all cannot hide a test bug. They validate everything except the LLM's own classification quality (see §8 for that). `TODAY` is pinned to **Monday 2026-11-30**, so "next Monday" is always 2026-12-07.

### `tests/helpers.py`
```python
"""Test utilities: a scripted LLM (no network) and an app factory pinned to a fixed 'today'."""
from __future__ import annotations

import dataclasses
import os
import unittest
import uuid
from datetime import date

import psycopg
from psycopg import sql

from app.config import Settings
from app.container import build_container

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL") or Settings().database_url
TODAY = date(2026, 11, 30)  # a Monday -> "next Monday" == 2026-12-07


class UnexpectedLLMCall(BaseException):
    """BaseException on purpose: the orchestrator's catch-all (Exception) must NOT hide a test bug."""


class ScriptedLLM:
    """Returns queued JSON dicts per call name. An Exception in the queue is raised (outage simulation)."""

    configured = True

    def __init__(self, planner=None, answers=None):
        self.queues = {"planner-llm": list(planner or []), "policy-answer-llm": list(answers or [])}
        self.calls: list[str] = []

    def complete_json(self, *, name, system, user, model):
        self.calls.append(name)
        queue = self.queues[name]
        if not queue:
            raise UnexpectedLLMCall(f"unexpected LLM call: {name}")
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def n(self, name: str) -> int:
        return self.calls.count(name)


def plan(*intents, employee_id=None) -> dict:
    return {"employee_id": employee_id, "intents": list(intents)}


def policy(q): return {"type": "policy_question", "question": q}
def balance(): return {"type": "check_balance"}
def apply(leave_type=None, date=None, days=None):
    return {"type": "apply_leave", "leave_type": leave_type, "start_date_text": date, "days": days}
def status(request_id=None): return {"type": "leave_status", "request_id": request_id}
CONFIRM = {"type": "confirm"}
CANCEL = {"type": "cancel_draft"}
def unsupported(t): return {"type": "unsupported", "text": t}
def answer(text, ids=("c1",)): return {"answerable": True, "answer": text, "source_ids": list(ids)}
NOT_FOUND = {"answerable": False, "answer": "", "source_ids": []}


def drop_schema(schema: str) -> None:
    """Remove a throw-away test schema and everything in it."""
    with psycopg.connect(TEST_DATABASE_URL, autocommit=True, connect_timeout=5) as conn:
        conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))


def isolated_settings(case: unittest.TestCase) -> Settings:
    """Settings pointing at a unique PostgreSQL schema that is dropped when the test ends."""
    schema = f"test_{uuid.uuid4().hex}"
    case.addCleanup(drop_schema, schema)  # registered first, so it runs after the pools are closed
    return dataclasses.replace(Settings(), database_url=TEST_DATABASE_URL, db_schema=schema,
                               db_connect_timeout_s=5.0)


class AppTestCase(unittest.TestCase):
    def setUp(self):
        self.settings = isolated_settings(self)

    def make(self, llm=None):
        """Build a fresh app (simulates a process restart) on the SAME database schema."""
        old = getattr(self, "container", None)
        if old:
            old.close()
        self.llm = llm or ScriptedLLM()
        self.container = build_container(self.settings, self.llm, today_fn=lambda: TODAY)
        self.addCleanup(self.container.close)
        self.orch = self.container.orchestrator
        return self.orch

    def chat(self, session, message):
        return self.orch.handle_turn(session, message)
```
### `tests/test_rules.py`
```python
import unittest
from datetime import date

from app.domain import rules
from app.domain.models import LeaveInput

TODAY = date(2026, 11, 30)


def check(**kw):
    base = dict(employee_id="E101", leave_type="sick", start_date=date(2026, 12, 7), days=1)
    avail = kw.pop("available", 8)
    dup = kw.pop("duplicate", False)
    base.update(kw)
    return rules.validate(LeaveInput(**base), today=TODAY, available=avail, duplicate=dup)


def codes(r):
    return [v.code for v in r.violations]


class RuleTests(unittest.TestCase):
    def test_sick_up_to_two_days_is_submitted(self):
        for d in (1, 2):
            self.assertEqual(check(days=d).status, "SUBMITTED")

    def test_sick_more_than_two_days_needs_medical_review(self):
        for d in (3, 8):
            self.assertEqual(check(days=d).status, "PENDING_MEDICAL_DOC_REVIEW")

    def test_other_types_never_need_medical_review(self):
        self.assertEqual(check(leave_type="annual", days=5, available=14).status, "SUBMITTED")

    def test_days_must_be_positive_whole(self):
        for bad in (0, -1, 2.5):
            self.assertIn(rules.DAYS_NOT_POSITIVE_WHOLE, codes(check(days=bad)), bad)

    def test_days_cannot_exceed_balance(self):
        self.assertIn(rules.DAYS_EXCEED_BALANCE, codes(check(days=9, available=8)))
        self.assertTrue(check(days=8, available=8).ok)  # exactly the balance is fine

    def test_zero_balance(self):
        self.assertIn(rules.DAYS_EXCEED_BALANCE, codes(check(leave_type="casual", days=1, available=0)))

    def test_past_date_rejected_today_allowed(self):
        self.assertIn(rules.START_DATE_PAST, codes(check(start_date=date(2026, 11, 29))))
        self.assertTrue(check(start_date=TODAY).ok)

    def test_duplicate_rejected(self):
        self.assertIn(rules.DUPLICATE_REQUEST, codes(check(duplicate=True)))

    def test_unsupported_leave_type(self):
        self.assertIn(rules.UNSUPPORTED_LEAVE_TYPE, codes(check(leave_type="maternity", available=None)))

    def test_casual_cap(self):
        self.assertIn(rules.CASUAL_CAP_EXCEEDED, codes(check(leave_type="casual", days=4, available=6)))
        self.assertTrue(check(leave_type="casual", days=3, available=6).ok)

    def test_partial_input_still_validates_known_fields(self):
        r = rules.validate(LeaveInput("E101", "casual", None, 50), today=TODAY, available=4, duplicate=False)
        self.assertEqual(codes(r), [rules.DAYS_EXCEED_BALANCE])
        self.assertIsNone(r.status)  # incomplete -> no status yet


if __name__ == "__main__":
    unittest.main()
```
### `tests/test_parsing.py`
```python
import unittest
from datetime import date

from app.domain.parsing import coerce_days, normalize_leave_type, parse_date_text

MON = date(2026, 11, 30)  # Monday


class ParsingTests(unittest.TestCase):
    def test_relative_dates(self):
        cases = {"today": MON, "tomorrow": date(2026, 12, 1), "next Monday": date(2026, 12, 7),
                 "monday": date(2026, 12, 7), "this monday": MON, "next friday": date(2026, 12, 4),
                 "on Wednesday": date(2026, 12, 2)}
        for text, expected in cases.items():
            self.assertEqual(parse_date_text(text, MON), expected, text)

    def test_absolute_dates(self):
        cases = {"2026-12-07": date(2026, 12, 7), "07/12/2026": date(2026, 12, 7),
                 "7 Dec": date(2026, 12, 7), "December 7th": date(2026, 12, 7),
                 "5 Jan": date(2027, 1, 5), "7 December 2026": date(2026, 12, 7)}
        for text, expected in cases.items():
            self.assertEqual(parse_date_text(text, MON), expected, text)

    def test_garbage_is_none(self):
        for text in ("", None, "soon", "next week", "2026-02-31", "31/02/2026", "banana"):
            self.assertIsNone(parse_date_text(text, MON), text)

    def test_days(self):
        self.assertEqual(coerce_days("3"), 3)
        self.assertEqual(coerce_days(2.0), 2)
        self.assertEqual(coerce_days("three"), 3)
        self.assertEqual(coerce_days(2.5), 2.5)  # kept so the whole-number rule can reject it
        for bad in (None, "many", True):
            self.assertIsNone(coerce_days(bad))

    def test_leave_type(self):
        self.assertEqual(normalize_leave_type("Sick Leave"), "sick")
        self.assertEqual(normalize_leave_type("CL"), "casual")
        self.assertEqual(normalize_leave_type("Maternity"), "maternity")
        self.assertIsNone(normalize_leave_type("  "))

    def test_leave_type_plural_and_suffix_aliases(self):
        # Task 1 review: missing alias normalisation. Plurals/suffixes must not become "unsupported".
        for raw, expected in {"sick leaves": "sick", "Casual Days": "casual", "annual leave.": "annual",
                              "PTO": "annual", "maternity leave": "maternity"}.items():
            self.assertEqual(normalize_leave_type(raw), expected, raw)


if __name__ == "__main__":
    unittest.main()
```
### `tests/test_rag.py`
```python
import unittest

from app.config import Settings
from app.rag.answerer import PolicyAnswerer
from app.rag.chunker import load_policy_chunks
from app.rag.retriever import BM25Retriever
from tests.helpers import NOT_FOUND, ScriptedLLM, answer


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = Settings()
        cls.chunks = load_policy_chunks(cls.settings.policies_dir)
        cls.retriever = BM25Retriever(cls.chunks)

    def test_all_five_documents_are_indexed_with_metadata(self):
        self.assertEqual({c.source for c in self.chunks}, {
            "leave_policy.md", "wfh_policy.md", "holiday_calendar.md",
            "travel_and_expense_policy.md", "benefits_and_workplace_policy.md"})
        self.assertTrue(all(c.doc_id and c.heading is not None for c in self.chunks))

    def test_questions_route_to_the_right_document(self):
        cases = {
            "What is the sick leave carry-forward rule?": "leave_policy.md",
            "Can I work from abroad?": "wfh_policy.md",
            "What are the December holidays?": "holiday_calendar.md",
            "What is the hotel limit per night in Mumbai?": "travel_and_expense_policy.md",
            "How much is the L&D allowance?": "benefits_and_workplace_policy.md",
        }
        for q, source in cases.items():
            top = self.retriever.search(q, 3)
            self.assertIn(source, [h.chunk.source for h in top], q)

    def test_unrelated_query_has_no_hits(self):
        self.assertEqual(self.retriever.search("xyzzy plugh", 4), [])


class AnswererTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings()
        self.retriever = BM25Retriever(load_policy_chunks(self.settings.policies_dir))

    def make(self, llm):
        return PolicyAnswerer(self.retriever, llm, self.settings)

    def test_grounded_answer_carries_a_citation(self):
        llm = ScriptedLLM(answers=[answer("Sick leave cannot be carried forward.", ["c1"])])
        res = self.make(llm).answer("What is the sick leave carry-forward rule?")
        self.assertTrue(res.answerable)
        self.assertTrue(res.citations and "leave_policy.md" in res.citations[0])

    def test_model_refusal_is_respected(self):
        res = self.make(ScriptedLLM(answers=[NOT_FOUND])).answer("What is the dress code?")
        self.assertFalse(res.answerable)

    def test_no_relevant_chunks_refuses_without_calling_llm(self):
        llm = ScriptedLLM()
        res = self.make(llm).answer("What is the CEO's salary?")  # best BM25 score is below the floor
        self.assertFalse(res.answerable)
        self.assertEqual(llm.calls, [])

    def test_invented_source_ids_fall_back_to_a_real_citation(self):
        llm = ScriptedLLM(answers=[answer("Up to 14 calendar days per year.", ["c99", "zzz"])])
        res = self.make(llm).answer("Can I work from abroad?")
        self.assertTrue(res.citations and "wfh_policy.md" in res.citations[0])

    def test_answerable_true_with_empty_text_is_treated_as_refusal(self):
        res = self.make(ScriptedLLM(answers=[answer("   ")])).answer("Can I work from abroad?")
        self.assertFalse(res.answerable)


if __name__ == "__main__":
    unittest.main()
```
### `tests/test_multi_intent.py`
```python
"""Acceptance scenarios 1 & 2 plus other multi-intent behaviour."""
from tests.helpers import (CONFIRM, NOT_FOUND, AppTestCase, ScriptedLLM, answer, apply, balance, plan,
                           policy, unsupported)


class MultiIntentTests(AppTestCase):
    def test_scenario_1_policy_plus_balance(self):
        self.make(ScriptedLLM(
            planner=[plan(policy("What is the sick leave carry-forward rule?"), balance(), employee_id="E101")],
            answers=[answer("Sick leave cannot be carried forward; unused days lapse on Dec 31.")]))
        r = self.chat("s1", "What is the sick leave carry-forward rule, and how many sick leaves do I have left? I'm E101")
        self.assertIn("leave_policy.md", r.reply)                  # citation
        self.assertIn("Sick: 8 day(s) available", r.reply)         # E101 has 8 sick days
        self.assertEqual(r.intents, ["policy_question", "check_balance"])

    def test_scenario_2_two_policy_answers_and_one_unavailable(self):
        self.make(ScriptedLLM(
            planner=[plan(policy("Can I work from abroad?"), policy("What are the December holidays?"),
                          policy("What is the CEO's salary?"))],
            answers=[answer("Up to 14 calendar days per year with approvals."),
                     answer("Dec 24 half day, Dec 25 and Dec 31 holidays."),
                     NOT_FOUND]))
        r = self.chat("s2", "Can I work from abroad, what are the December holidays, and what is the CEO's salary?")
        self.assertIn("wfh_policy.md", r.reply)
        self.assertIn("holiday_calendar.md", r.reply)
        self.assertIn("isn't available in the HR knowledge base", r.reply)
        self.assertEqual(r.reply.count("_Source:"), 2)             # the refusal has no fabricated source

    def test_policy_and_balance_run_even_when_apply_needs_more_info(self):
        self.make(ScriptedLLM(
            planner=[plan(policy("Can I work from abroad?"), balance(), apply("sick", "next Monday", 3), employee_id="E101")],
            answers=[answer("Up to 14 days.")]))
        r = self.chat("s3", "I'm E101: can I work abroad? my balance? and apply for 3 sick days next Monday")
        self.assertIn("Up to 14 days", r.reply)
        self.assertIn("Leave balances", r.reply)
        self.assertEqual(r.draft_status, "AWAITING_CONFIRMATION")  # write intent still needs confirmation
        self.assertIsNone(r.record)

    def test_balance_without_employee_id_still_answers_policy_and_asks_once(self):
        self.make(ScriptedLLM(planner=[plan(policy("Can I work from abroad?"), balance(), apply("sick", "next Monday", 3))],
                              answers=[answer("Up to 14 days.")]))
        r = self.chat("s4", "abroad? balance? apply 3 sick days next monday")
        self.assertIn("Up to 14 days", r.reply)
        self.assertEqual(r.reply.lower().count("employee id"), 2)  # one ask for balance, one gentle note
        self.assertIn("Once I have your employee ID", r.reply)

    def test_unsupported_request_does_not_disrupt_valid_intents(self):
        self.make(ScriptedLLM(
            planner=[plan(unsupported("Book a flight to Delhi"), policy("What is the hotel limit in Mumbai?"))],
            answers=[answer("Up to Rs 7,500/night in Tier-1 cities.")]))
        r = self.chat("s5", "Book me a flight to Delhi and what's the hotel limit in Mumbai?")
        self.assertIn("outside what I can do", r.reply)
        self.assertIn("7,500", r.reply)

    def test_policy_question_while_confirmation_pending_keeps_the_draft(self):
        self.make(ScriptedLLM(
            planner=[plan(apply("sick", "next Monday", 2), employee_id="E101"), plan(policy("Can I work from abroad?"))],
            answers=[answer("Up to 14 days.")]))
        self.chat("s6", "I'm E101, apply 2 sick days next monday")
        r = self.chat("s6", "unrelated: can I work from abroad?")
        self.assertEqual(r.draft_status, "AWAITING_CONFIRMATION")
        r = self.chat("s6", "confirm")
        self.assertIsNotNone(r.record)

    def test_malformed_planner_output_is_ignored_safely(self):
        self.make(ScriptedLLM(planner=[{"intents": [{"type": "drop_database"}, "junk", {"type": "greeting"}]}]))
        r = self.chat("s7", "hello")
        self.assertEqual(r.intents, ["greeting"])
```
### `tests/test_leave_flow.py`
```python
"""Acceptance scenarios 3, 4, 5 + confirmation / cancellation / slot-filling behaviour."""
from tests.helpers import CANCEL, CONFIRM, AppTestCase, ScriptedLLM, apply, balance, plan


class LeaveFlowTests(AppTestCase):
    def records(self, emp="E101"):
        return self.container.leave_service.list_requests(emp, 50)

    def test_scenario_3_balance_now_then_confirmation_required(self):
        self.make(ScriptedLLM(planner=[plan(balance(), apply("sick", "next Monday", 3), employee_id="E101")]))
        r = self.chat("a", "I'm E101. Check my leave balance and apply for 3 days of sick leave starting next Monday.")
        self.assertIn("Sick: 8 day(s) available", r.reply)                 # balance returned immediately
        self.assertIn("PENDING_MEDICAL_DOC_REVIEW", r.reply)                # flagged
        self.assertIn("Monday, 07 Dec 2026", r.reply)                       # date resolved deterministically
        self.assertIn('"confirm"', r.reply)                                 # explicit confirmation requested
        self.assertEqual(r.draft_status, "AWAITING_CONFIRMATION")
        self.assertEqual(self.records(), [])                                # nothing written yet

    def test_scenario_4_modify_invalidates_confirmation_then_confirm(self):
        self.make(ScriptedLLM(planner=[plan(apply("sick", "next Monday", 3), employee_id="E101"),
                                       plan(apply(days=2))]))
        self.chat("a", "I'm E101, apply for 3 days sick leave starting next Monday")
        r = self.chat("a", "Actually, make it 2 days instead.")
        self.assertIn("SUBMITTED", r.reply)
        self.assertNotIn("PENDING_MEDICAL", r.reply)                        # revalidated: 2 days -> SUBMITTED
        self.assertEqual(r.draft_status, "AWAITING_CONFIRMATION")           # fresh confirmation requested
        self.assertEqual(self.records(), [])                                # still nothing written
        planner_calls = self.llm.n("planner-llm")
        r = self.chat("a", "Confirm")                                       # fast path: no LLM needed
        self.assertEqual(self.llm.n("planner-llm"), planner_calls)
        rec = r.record
        self.assertEqual((rec.days, rec.status, rec.leave_type), (2, "SUBMITTED", "sick"))
        self.assertEqual(len(self.records()), 1)
        self.assertIsNone(r.draft_status)

    def test_scenario_5_over_balance_rejected_then_recovers_with_valid_days(self):
        self.make(ScriptedLLM(planner=[plan(apply("casual", None, 50), employee_id="E101"), plan(CONFIRM),
                                       plan(apply(None, "2026-12-09", 2))]))
        r = self.chat("a", "I'm E101. Apply for 50 days of casual leave.")
        self.assertIn("only 4 are available", r.reply)
        self.assertIn("Nothing has been submitted", r.reply)
        self.assertNotEqual(r.draft_status, "AWAITING_CONFIRMATION")
        self.assertEqual(self.records(), [])
        r = self.chat("a", "confirm")                                       # cannot confirm a rejected request
        self.assertIsNone(r.record)
        self.assertEqual(self.records(), [])
        # --- recovery: valid input continues the SAME draft (casual remembered) and can be submitted
        r = self.chat("a", "ok, 2 days from 2026-12-09")
        self.assertEqual(r.draft_status, "AWAITING_CONFIRMATION")
        self.assertIn("Casual", r.reply)
        rec = self.chat("a", "confirm").record
        self.assertEqual((rec.leave_type, rec.days, rec.status), ("casual", 2, "SUBMITTED"))
        self.assertEqual(len(self.records()), 1)

    def test_modification_that_breaks_a_rule_is_rejected_then_recovers(self):
        self.make(ScriptedLLM(planner=[plan(apply("sick", "next Monday", 2), employee_id="E101"), plan(apply(days=99)),
                                       plan(CONFIRM), plan(apply(days=1))]))
        self.chat("a", "I'm E101 apply 2 sick days next monday")
        r = self.chat("a", "make it 99 days")
        self.assertIn("only 8 are available", r.reply)
        self.assertNotEqual(r.draft_status, "AWAITING_CONFIRMATION")
        self.assertIsNone(self.chat("a", "confirm").record)
        self.assertEqual(self.records(), [])
        # --- recovery: a valid day count brings the draft back to confirmation, then it is recorded
        r = self.chat("a", "fine, 1 day")
        self.assertEqual(r.draft_status, "AWAITING_CONFIRMATION")
        rec = self.chat("a", "confirm").record
        self.assertEqual((rec.days, rec.start_date.isoformat()), (1, "2026-12-07"))

    def test_cancel_before_confirming_creates_no_record(self):
        self.make(ScriptedLLM(planner=[plan(apply("annual", "2026-12-14", 2), employee_id="E102"), plan(CONFIRM)]))
        self.chat("a", "I'm E102 apply 2 annual days from 2026-12-14")
        r = self.chat("a", "cancel")
        self.assertIn("No leave record was created", r.reply)
        self.assertIsNone(r.draft_status)
        self.assertEqual(self.records("E102"), [])
        self.assertIsNone(self.chat("a", "confirm").record)                 # nothing left to confirm

    def test_details_collected_across_turns_without_repeating(self):
        self.make(ScriptedLLM(planner=[plan(apply("casual", None, None)), plan(apply(days=2), employee_id="E105"),
                                       plan(apply(None, "2026-12-09", None))]))
        r = self.chat("a", "I want casual leave")
        self.assertIn("employee ID", r.reply)
        r = self.chat("a", "E105, 2 days")                                  # leave type remembered
        self.assertIn("start date", r.reply)
        self.assertNotIn("leave type", r.reply)
        r = self.chat("a", "starting 2026-12-09")                           # employee/type/days remembered
        self.assertEqual(r.draft_status, "AWAITING_CONFIRMATION")
        self.assertIn("E105", r.reply)
        self.assertIn("Casual", r.reply)

    def test_changing_employee_mid_confirmation_invalidates_it(self):
        self.make(ScriptedLLM(planner=[plan(apply("annual", "2026-12-14", 2), employee_id="E101"), plan(employee_id="E102")]))
        self.chat("a", "I'm E101 apply 2 annual days 2026-12-14")
        r = self.chat("a", "sorry, I'm actually E102")
        self.assertIn("E102", r.reply)
        self.assertEqual(r.draft_status, "AWAITING_CONFIRMATION")           # re-summarised for new employee
        self.assertEqual(self.chat("a", "confirm").record.employee_id, "E102")

    def test_duplicate_request_is_rejected_then_recovers_with_new_date(self):
        self.make(ScriptedLLM(planner=[plan(apply("annual", "2026-12-14", 2), employee_id="E101"),
                                       plan(apply("annual", "2026-12-14", 1)),
                                       plan(apply(None, "2026-12-21", None))]))
        self.chat("a", "I'm E101 apply 2 annual days 2026-12-14")
        self.assertIsNotNone(self.chat("a", "confirm").record)
        r = self.chat("a", "apply 1 annual day on 2026-12-14")
        self.assertIn("already exists", r.reply)
        self.assertNotEqual(r.draft_status, "AWAITING_CONFIRMATION")
        self.assertEqual(len(self.records()), 1)
        # --- recovery: only the date is re-asked; a new date succeeds
        self.assertIn("start date", r.reply)
        r = self.chat("a", "then 2026-12-21")
        self.assertEqual(r.draft_status, "AWAITING_CONFIRMATION")
        self.assertEqual(self.chat("a", "confirm").record.start_date.isoformat(), "2026-12-21")
        self.assertEqual(len(self.records()), 2)

    def test_past_and_unparseable_dates_then_recovers(self):
        self.make(ScriptedLLM(planner=[plan(apply("sick", "2026-11-01", 1), employee_id="E101"),
                                       plan(apply(None, "someday", None)),
                                       plan(apply(None, "2026-12-08", None))]))
        r = self.chat("a", "I'm E101 sick leave on 2026-11-01 for a day")
        self.assertIn("in the past", r.reply)
        r = self.chat("a", "someday")
        self.assertIn("couldn't understand the date", r.reply)
        self.assertEqual(self.records(), [])
        # --- recovery: a valid date completes the draft; confirm records it
        r = self.chat("a", "2026-12-08")
        self.assertEqual(r.draft_status, "AWAITING_CONFIRMATION")
        rec = self.chat("a", "confirm").record
        self.assertEqual((rec.leave_type, rec.start_date.isoformat(), rec.days), ("sick", "2026-12-08", 1))

    def test_balance_decreases_after_submission(self):
        self.make(ScriptedLLM(planner=[plan(apply("sick", "2026-12-08", 2), employee_id="E101"), plan(balance())]))
        self.chat("a", "I'm E101 sick 2 days 2026-12-08")
        self.chat("a", "confirm")
        r = self.chat("a", "what's my balance")
        self.assertIn("Sick: 6 day(s) available", r.reply)

    def test_second_request_cannot_exceed_remaining_balance(self):
        self.make(ScriptedLLM(planner=[plan(apply("sick", "2026-12-08", 2), employee_id="E102"),
                                       plan(apply("sick", "2026-12-15", 1))]))     # E102 only has 2 sick days
        self.chat("a", "I'm E102 sick 2 days 2026-12-08")
        self.chat("a", "confirm")
        r = self.chat("a", "another sick day on 2026-12-15")
        self.assertIn("only 0 are available", r.reply)
        # --- recovery: switching to a leave type with balance completes the same draft
        self.llm.queues["planner-llm"].append(plan(apply("annual", None, 1)))
        self.assertEqual(self.chat("a", "make it 1 annual day").draft_status, "AWAITING_CONFIRMATION")
        self.assertEqual(self.chat("a", "confirm").record.leave_type, "annual")

    def test_unsupported_leave_type_is_redirected(self):
        self.make(ScriptedLLM(planner=[plan(apply("maternity", "2026-12-14", 10), employee_id="E101")]))
        r = self.chat("a", "I'm E101 maternity leave from 2026-12-14 for 10 days")
        self.assertIn("HR portal", r.reply)
        self.assertEqual(self.records(), [])
        # --- recovery: a supported type keeps the date and goes on to a record
        self.llm.queues["planner-llm"].append(plan(apply("annual", None, 2)))
        self.assertEqual(self.chat("a", "annual, 2 days then").draft_status, "AWAITING_CONFIRMATION")
        self.assertEqual(self.chat("a", "confirm").record.start_date.isoformat(), "2026-12-14")

    def test_confirm_with_nothing_pending(self):
        self.make(ScriptedLLM(planner=[plan(CONFIRM)]))
        r = self.chat("a", "yes please do it")                              # no draft -> LLM path, then safe no-op
        self.assertIn("no pending leave request", r.reply)
        # --- recovery: a real request afterwards works normally
        self.llm.queues["planner-llm"].append(plan(apply("annual", "2026-12-14", 1), employee_id="E101"))
        self.chat("a", "I'm E101 1 annual day 2026-12-14")
        self.assertIsNotNone(self.chat("a", "confirm").record)

    def test_repeated_confirm_does_not_create_a_second_record(self):
        self.make(ScriptedLLM(planner=[plan(apply("annual", "2026-12-14", 2), employee_id="E101"), plan(CONFIRM)]))
        self.chat("a", "I'm E101 apply 2 annual days 2026-12-14")
        self.chat("a", "confirm")
        r = self.chat("a", "confirm")
        self.assertIsNone(r.record)
        self.assertEqual(len(self.records()), 1)
```
### `tests/test_robustness.py`
```python
"""Session isolation, persistence across restart (scenario 6), and graceful failure handling."""
from app.llm.client import LLMError
from tests.helpers import CONFIRM, AppTestCase, ScriptedLLM, apply, balance, plan, policy, status, answer


class PersistenceTests(AppTestCase):
    def test_scenario_6_record_survives_restart(self):
        self.make(ScriptedLLM(planner=[plan(apply("sick", "next Monday", 2), employee_id="E101")]))
        self.chat("s", "I'm E101 sick 2 days next Monday")
        rid = self.chat("s", "confirm").record.request_id

        # --- "restart": brand-new process, new session, same database file -----------------------
        self.make(ScriptedLLM(planner=[plan(status(rid), employee_id="E101")]))
        r = self.chat("brand-new-session", f"I'm E101, what's the status of {rid}?")
        self.assertIn(rid, r.reply)
        self.assertIn("SUBMITTED", r.reply)
        self.assertEqual(self.container.leave_service.get_request(rid).days, 2)

    def test_status_without_id_uses_last_request_then_employee_history(self):
        self.make(ScriptedLLM(planner=[plan(apply("annual", "2026-12-14", 1), employee_id="E101"), plan(status())]))
        self.chat("s", "I'm E101 1 annual day 2026-12-14")
        rid = self.chat("s", "confirm").record.request_id
        self.assertIn(rid, self.chat("s", "status of my request?").reply)

    def test_pending_confirmation_survives_restart(self):
        self.make(ScriptedLLM(planner=[plan(apply("annual", "2026-12-14", 1), employee_id="E101")]))
        self.chat("s", "I'm E101 1 annual day 2026-12-14")
        self.make(ScriptedLLM())                                          # restart; confirm needs no LLM
        self.assertIsNotNone(self.chat("s", "confirm").record)

    def test_cannot_read_another_employees_request(self):
        self.make(ScriptedLLM(planner=[plan(apply("annual", "2026-12-14", 1), employee_id="E101")]))
        self.chat("s1", "I'm E101 1 annual day 2026-12-14")
        rid = self.chat("s1", "confirm").record.request_id
        self.llm.queues["planner-llm"].append(plan(status(rid), employee_id="E102"))
        r = self.chat("s2", f"I'm E102, status of {rid}")
        self.assertIn("couldn't find any leave requests", r.reply)
        # --- recovery: the owner can still read it
        self.llm.queues["planner-llm"].append(plan(status(rid), employee_id="E101"))
        self.assertIn("SUBMITTED", self.chat("s3", f"I'm E101, status of {rid}").reply)

    def test_status_requires_employee_id_then_recovers(self):
        self.make(ScriptedLLM(planner=[plan(apply("annual", "2026-12-14", 1), employee_id="E101")]))
        self.chat("s1", "I'm E101 1 annual day 2026-12-14")
        rid = self.chat("s1", "confirm").record.request_id
        self.llm.queues["planner-llm"] += [plan(status(rid)), plan(status(rid), employee_id="E101")]
        r = self.chat("anon", "status of my leave?")
        self.assertIn("employee ID", r.reply)
        self.assertNotIn("SUBMITTED", r.reply)
        self.assertIn("SUBMITTED", self.chat("anon", f"I'm E101, status of {rid}").reply)

    def test_switching_employee_hides_previous_last_request(self):
        self.make(ScriptedLLM(planner=[plan(apply("annual", "2026-12-14", 1), employee_id="E101")]))
        self.chat("s", "I'm E101 1 annual day 2026-12-14")
        rid = self.chat("s", "confirm").record.request_id
        self.llm.queues["planner-llm"] += [plan(status(), employee_id="E102"), plan(status(), employee_id="E101")]
        self.assertNotIn(rid, self.chat("s", "I'm E102, status of my request?").reply)
        self.assertIn(rid, self.chat("s", "I'm E101 again, status?").reply)


class IsolationTests(AppTestCase):
    def test_sessions_do_not_share_state(self):
        self.make(ScriptedLLM(planner=[plan(apply("sick", "2026-12-08", 2), employee_id="E101"), plan(balance()), plan(CONFIRM)]))
        self.chat("A", "I'm E101 sick 2 days 2026-12-08")                 # session A has a pending draft + employee
        r = self.chat("B", "what's my balance?")                          # session B knows nothing about A
        self.assertIn("employee ID", r.reply)
        self.assertIsNone(r.draft_status)
        self.assertIsNone(self.chat("B", "confirm").record)               # B cannot confirm A's draft
        self.assertIsNotNone(self.chat("A", "confirm").record)            # A still can


class FailureHandlingTests(AppTestCase):
    def test_planner_outage_returns_friendly_message(self):
        self.make(ScriptedLLM(planner=[LLMError("boom")]))
        r = self.chat("s", "hello there")
        self.assertIn("trouble reaching my language model", r.reply)
        self.assertNotIn("Traceback", r.reply)

    def test_confirm_still_works_during_llm_outage(self):
        self.make(ScriptedLLM(planner=[plan(apply("annual", "2026-12-14", 1), employee_id="E101"), LLMError("down")]))
        self.chat("s", "I'm E101 1 annual day 2026-12-14")
        self.assertIsNotNone(self.chat("s", "yes").record)

    def test_policy_llm_failure_degrades_only_that_answer(self):
        self.make(ScriptedLLM(planner=[plan(policy("Can I work from abroad?"), balance(), employee_id="E101")],
                              answers=[LLMError("rate limited")]))
        r = self.chat("s", "abroad? and my balance? I'm E101")
        self.assertIn("couldn't reach the language model", r.reply)
        self.assertIn("Leave balances", r.reply)

    def test_unexpected_exception_is_hidden_from_user(self):
        self.make(ScriptedLLM(planner=[plan(balance(), employee_id="E101")]))
        self.container.leave_service.get_balances = lambda *_: 1 / 0
        r = self.chat("s", "balance E101")
        self.assertIn("something went wrong", r.reply)
        self.assertNotIn("ZeroDivision", r.reply)

    def test_one_failing_tool_does_not_hide_other_answers(self):
        # Task 1 review: tool errors other than input errors were not caught. Here the balance
        # tool crashes but the policy answer and the leave draft in the same message still work.
        self.make(ScriptedLLM(
            planner=[plan(policy("Can I work from abroad?"), balance(), apply("sick", "next Monday", 2),
                          employee_id="E101")],
            answers=[answer("Up to 14 days.")]))
        self.container.leave_service.get_balances = lambda *_: 1 / 0
        r = self.chat("s", "abroad? balance? and 2 sick days next monday, I'm E101")
        self.assertIn("Up to 14 days", r.reply)
        self.assertIn("something went wrong while trying to check your leave balance", r.reply)
        self.assertEqual(r.draft_status, "AWAITING_CONFIRMATION")
        self.assertNotIn("ZeroDivision", r.reply)

    def test_session_load_failure_does_not_wipe_saved_state(self):
        self.make(ScriptedLLM(planner=[plan(apply("annual", "2026-12-14", 1), employee_id="E101")]))
        self.chat("s", "I'm E101 1 annual day 2026-12-14")
        sessions = self.orch.sessions
        real_load = sessions.load
        sessions.load = lambda *_: 1 / 0                                  # transient DB failure
        r = self.chat("s", "confirm")
        self.assertIn("something went wrong", r.reply)
        sessions.load = real_load                                         # DB back
        self.assertIsNotNone(self.chat("s", "confirm").record)            # draft was NOT overwritten

    def test_invalid_inputs(self):
        self.make(ScriptedLLM(planner=[plan(balance(), employee_id="E999")]))
        self.assertIn("couldn't find an employee", self.chat("s", "balance E999").reply)
        self.assertIn("Hi!", self.chat("s", "   ").reply)                 # empty message -> greeting, no crash
        # --- recovery: a valid ID in the same session works
        self.llm.queues["planner-llm"].append(plan(balance(), employee_id="E101"))
        self.assertIn("Leave balances", self.chat("s", "balance E101").reply)

    def test_write_flow_failure_keeps_read_answers_then_recovers(self):
        self.make(ScriptedLLM(planner=[plan(balance(), apply("sick", "next Monday", 2), employee_id="E101"),
                                       plan(apply("sick", "next Monday", 2))]))
        service = self.container.leave_service
        real_validate = service.validate
        service.validate = lambda *_: 1 / 0
        r = self.chat("s", "I'm E101, balance and 2 sick days next monday")
        self.assertIn("Leave balances", r.reply)
        self.assertIn("something went wrong while processing your leave request", r.reply)
        self.assertNotIn("ZeroDivision", r.reply)
        service.validate = real_validate
        self.assertEqual(self.chat("s", "try again").draft_status, "AWAITING_CONFIRMATION")
        self.assertIsNotNone(self.chat("s", "confirm").record)
```
### `tests/test_llm_client.py`
````python
"""LLM client: JSON parsing plus the retry / give-up policy, tested against a fake SDK (no network)."""
import dataclasses
import unittest
from types import SimpleNamespace
from unittest import mock

from app.config import Settings
from app.llm.client import GroqLLM, LLMError, _parse_json


# Exception classes are matched by NAME in client.py, so these stand in for the openai SDK's errors.
class RateLimitError(Exception):
    pass


class APITimeoutError(Exception):
    pass


class AuthenticationError(Exception):
    pass


class _FakeCompletions:
    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    def create(self, **kwargs):
        self.calls += 1
        item = self.outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=item))])


def _llm_with(outcomes, retries=2):
    llm = GroqLLM(dataclasses.replace(Settings(), groq_api_key="test-key", llm_max_retries=retries))
    fake = _FakeCompletions(outcomes)
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=fake))  # bypass the real SDK
    return llm, fake


@mock.patch("app.llm.client.time.sleep", lambda *_: None)  # no real backoff waits in tests
class RetryPolicyTests(unittest.TestCase):
    def call(self, llm):
        return llm.complete_json(name="t", system="s", user="u", model="m")

    def test_transient_errors_are_retried_then_succeed(self):
        llm, fake = _llm_with([RateLimitError("429"), APITimeoutError("slow"), '{"ok": true}'])
        self.assertEqual(self.call(llm), {"ok": True})
        self.assertEqual(fake.calls, 3)

    def test_invalid_json_is_retried(self):
        llm, fake = _llm_with(["not json", '{"ok": 1}'])
        self.assertEqual(self.call(llm), {"ok": 1})
        self.assertEqual(fake.calls, 2)

    def test_non_retriable_error_fails_immediately(self):
        llm, fake = _llm_with([AuthenticationError("401 bad key"), '{"never": "reached"}'])
        with self.assertRaises(LLMError):
            self.call(llm)
        self.assertEqual(fake.calls, 1)

    def test_gives_up_after_max_retries(self):
        llm, fake = _llm_with([RateLimitError("429")] * 5, retries=2)
        with self.assertRaises(LLMError):
            self.call(llm)
        self.assertEqual(fake.calls, 3)  # 1 attempt + 2 retries, then a clean LLMError


class LLMClientTests(unittest.TestCase):
    def test_parse_json_strips_code_fences(self):
        self.assertEqual(_parse_json('```json\n{"a": 1}\n```'), {"a": 1})

    def test_invalid_or_non_object_json_raises_llm_error(self):
        for bad in ("not json", "[1, 2]", ""):
            with self.assertRaises(LLMError):
                _parse_json(bad)

    def test_missing_api_key_is_a_clean_llm_error(self):
        llm = GroqLLM(dataclasses.replace(Settings(), groq_api_key=""))
        self.assertFalse(llm.configured)
        with self.assertRaises(LLMError):
            llm.complete_json(name="x", system="s", user="u", model="m")
````
### `tests/test_api.py`
```python
"""HTTP-layer tests. Skipped automatically when FastAPI/httpx are not installed."""
import importlib.util
import unittest

from tests.helpers import ScriptedLLM, apply, isolated_settings, plan

HAVE_FASTAPI = bool(importlib.util.find_spec("fastapi") and importlib.util.find_spec("httpx"))


@unittest.skipUnless(HAVE_FASTAPI, "fastapi/httpx not installed")
class ApiTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient

        from app.main import create_app

        settings = isolated_settings(self)
        self.llm = ScriptedLLM(planner=[plan(apply("annual", "2026-12-28", 2), employee_id="E101")])
        self.app = create_app(settings, self.llm)
        self.client = TestClient(self.app)
        self.client.__enter__()                       # runs the lifespan hook (builds the container)
        self.addCleanup(self.client.__exit__, None, None, None)

    def test_health(self):
        self.assertEqual(self.client.get("/health").json()["database"], "ok")

    def test_health_reports_database_outage_then_recovers(self):
        db = self.app.state.container.db
        real_ping = db.ping
        db.ping = lambda: 1 / 0
        r = self.client.get("/health")
        self.assertEqual((r.status_code, r.json()["database"]), (503, "unavailable"))
        db.ping = real_ping
        self.assertEqual(self.client.get("/health").status_code, 200)

    def test_chat_confirm_and_fetch_record(self):
        r = self.client.post("/chat", json={"message": "I'm E101 apply 2 annual days 2026-12-28"}).json()
        self.assertEqual(r["draft_status"], "AWAITING_CONFIRMATION")
        r2 = self.client.post("/chat", json={"message": "confirm", "session_id": r["session_id"]}).json()
        rid = r2["request_id"]
        self.assertTrue(rid)
        got = self.client.get(f"/leave-requests/{rid}")
        self.assertEqual(got.status_code, 200)
        self.assertEqual(got.json()["status"], "SUBMITTED")
        self.assertEqual(self.client.get("/leave-requests/LR-NOPE0000").status_code, 404)

    def test_validation_errors_are_422_not_500(self):
        self.assertEqual(self.client.post("/chat", json={"message": ""}).status_code, 422)
        self.assertEqual(self.client.post("/chat", json={"message": "hi", "session_id": "bad id!"}).status_code, 422)

    def test_chat_internal_error_is_clean_json_500(self):
        # Task 1 review: POST /chat had no try/except. A crash must give JSON, never a traceback.
        self.app.state.container.orchestrator.handle_turn = lambda *_: 1 / 0
        r = self.client.post("/chat", json={"message": "hello"})
        self.assertEqual(r.status_code, 500)
        self.assertIn("internal error", r.json()["detail"])
        self.assertNotIn("ZeroDivision", r.text)
        del self.app.state.container.orchestrator.handle_turn  # recovery: the real method is back
        self.assertEqual(self.client.post("/chat", json={"message": "I'm E101 2 annual days"}).status_code, 200)

    def test_history_endpoint_returns_conversation(self):
        sid = self.client.post("/chat", json={"message": "I'm E101 apply 2 annual days 2026-12-28"}).json()["session_id"]
        h = self.client.get(f"/sessions/{sid}/messages").json()
        self.assertEqual([m["role"] for m in h["messages"]], ["user", "assistant"])
        self.assertIn("E101", h["messages"][0]["content"])
        self.assertEqual(self.client.get("/sessions/unknown-session/messages").json()["messages"], [])
        self.assertEqual(self.client.get("/sessions/bad id!/messages").status_code, 422)
```

### `tests/test_postgres.py`
```python
"""PostgreSQL-specific behaviour: concurrency, the UNIQUE guard, rollback and unusual input."""
import threading
from datetime import date

from app.domain.leave_service import LeaveRejected
from app.domain.models import LeaveInput
from app.storage.leave_repo import DuplicateLeaveError
from tests.helpers import TODAY, AppTestCase, ScriptedLLM, plan

ROW = dict(employee_id="E101", leave_type="annual", start_date=date(2026, 12, 14), days=1, status="SUBMITTED")


class PostgresTests(AppTestCase):
    def submit_concurrently(self, requests):
        """Start all submissions at the same moment and return (records, rejections)."""
        barrier, ok, rejected, errors = threading.Barrier(len(requests)), [], [], []

        def worker(req):
            try:
                barrier.wait(timeout=10)
                ok.append(self.container.leave_service.submit(req, TODAY))
            except LeaveRejected as exc:
                rejected.append(exc)
            except Exception as exc:  # surfaced by the assertion below
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(r,)) for r in requests]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertEqual(errors, [])
        return ok, rejected

    def test_concurrent_submissions_cannot_overspend_balance(self):
        self.make()
        # E102 has 2 sick days. Eight different dates, so only the balance rule can stop them.
        reqs = [LeaveInput("E102", "sick", date(2026, 12, d), 1) for d in range(7, 15)]
        ok, rejected = self.submit_concurrently(reqs)
        self.assertEqual((len(ok), len(rejected)), (2, 6))
        self.assertEqual(self.container.leave_service.get_balances("E102")["sick"].available, 0)

    def test_concurrent_duplicates_create_one_record(self):
        self.make()
        ok, rejected = self.submit_concurrently([LeaveInput("E101", "annual", date(2026, 12, 14), 1)] * 6)
        self.assertEqual((len(ok), len(rejected)), (1, 5))

    def test_unique_constraint_leaves_transaction_usable(self):
        self.make()
        repo = self.container.leave_service.repo
        with self.container.db.tx() as conn:
            repo.insert(conn, **ROW)
            with self.assertRaises(DuplicateLeaveError):
                repo.insert(conn, **ROW)
            self.assertEqual(repo.committed_days(conn, "E101", "annual"), 1)  # not "aborted"

    def test_failed_transaction_rolls_back_then_next_write_succeeds(self):
        self.make()
        repo = self.container.leave_service.repo
        with self.assertRaises(RuntimeError):
            with self.container.db.tx() as conn:
                repo.insert(conn, **ROW)
                raise RuntimeError("boom")
        self.assertEqual(self.container.leave_service.list_requests("E101"), [])
        self.container.leave_service.submit(LeaveInput("E101", "annual", date(2026, 12, 14), 1), TODAY)
        self.assertEqual(len(self.container.leave_service.list_requests("E101")), 1)

    def test_nul_characters_do_not_break_persistence(self):
        self.make(ScriptedLLM(planner=[plan({"type": "unsupported", "text": "bad\x00text"})]))
        self.chat("s", "hi\x00there")
        history = self.container.sessions.recent_messages("s", 10)
        self.assertEqual([m["role"] for m in history], ["user", "assistant"])
        self.assertEqual(history[0]["content"], "hithere")
```
### `tests/test_ui.py`
```python
"""Streamlit UI: the API client's error handling, plus a headless run of the page."""
import importlib.util
import json
import unittest
from pathlib import Path
from unittest import mock

import httpx

from ui.api_client import ApiClient, ApiError

APP = str(Path(__file__).resolve().parent.parent / "ui" / "streamlit_app.py")


def client_with(handler):
    return ApiClient("http://test", transport=httpx.MockTransport(handler))


class ApiClientTests(unittest.TestCase):
    def test_chat_sends_session_and_message(self):
        def handler(request):
            self.assertEqual(json.loads(request.content), {"session_id": "s1", "message": "hi"})
            return httpx.Response(200, json={"reply": "Hello"})

        self.assertEqual(client_with(handler).chat("s1", "hi")["reply"], "Hello")

    def test_failures_become_api_error_then_next_call_recovers(self):
        def refuse(request):
            raise httpx.ConnectError("refused", request=request)

        def slow(request):
            raise httpx.ReadTimeout("slow", request=request)

        outcomes = [refuse, slow, lambda r: httpx.Response(500, json={}),
                    lambda r: httpx.Response(200, text="not json"),
                    lambda r: httpx.Response(200, json={"messages": []})]
        client = client_with(lambda request: outcomes.pop(0)(request))
        for expected in ("Can't reach", "too long", "HTTP 500", "Can't reach"):
            with self.assertRaisesRegex(ApiError, expected):
                client.history("s1")
        self.assertEqual(client.history("s1"), [])


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "streamlit not installed")
class StreamlitPageTests(unittest.TestCase):
    def test_chat_then_confirm_button(self):
        from streamlit.testing.v1 import AppTest

        sent = []

        def fake_chat(_self, session_id, message):
            sent.append(message)
            waiting = message != "confirm"
            return {"reply": "Please review" if waiting else "Recorded",
                    "draft_status": "AWAITING_CONFIRMATION" if waiting else None}

        with mock.patch.object(ApiClient, "history", lambda *a, **k: []), \
                mock.patch.object(ApiClient, "chat", fake_chat):
            app = AppTest.from_file(APP, default_timeout=30).run()
            app.chat_input[0].set_value("apply 2 sick days").run()
            next(b for b in app.button if b.label == "Confirm").click().run()

        self.assertFalse(app.exception)
        self.assertEqual(sent, ["apply 2 sick days", "confirm"])
        self.assertNotIn("Confirm", [b.label for b in app.button])
        self.assertEqual(app.chat_message[-1].markdown[0].value, "Recorded")

    def test_backend_down_shows_error_then_recovers(self):
        from streamlit.testing.v1 import AppTest

        def down(*_a, **_k):
            raise ApiError("Can't reach the HR assistant API.")

        with mock.patch.object(ApiClient, "history", down):
            app = AppTest.from_file(APP, default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertIn("Can't reach", app.error[0].value)
        with mock.patch.object(ApiClient, "history", lambda *a, **k: [{"role": "assistant", "content": "Back"}]):
            app.run()
        self.assertEqual(len(app.error), 0)
        self.assertEqual(app.chat_message[-1].markdown[0].value, "Back")
```

### `tests/test_docstrings.py`
```python
"""Guards the Task 1 review finding "no tool docstrings": the build fails if any tool or public method
of the agent's service / flow / repository classes is missing a docstring."""
import ast
import importlib.util
import inspect
import unittest
from pathlib import Path

from app.agent.leave_flow import LeaveFlow
from app.agent.orchestrator import Orchestrator
from app.agent.planner import Planner
from app.domain import rules
from app.domain.employees import EmployeeDirectory
from app.domain.leave_service import LeaveService
from app.llm.client import GroqLLM
from app.rag.answerer import PolicyAnswerer
from app.rag.retriever import BM25Retriever
from app.storage.db import Database
from app.storage.leave_repo import LeaveRepository
from app.storage.session_repo import SessionRepository
from ui.api_client import ApiClient

# Every function exposed to the agent as a tool. These need full Args/Returns sections.
TOOLS = {
    "rag.answer": PolicyAnswerer.answer,
    "get_balances": LeaveService.get_balances,
    "validate_leave": LeaveService.validate,
    "submit_leave": LeaveService.submit,
    "get_request": LeaveService.get_request,
    "list_requests": LeaveService.list_requests,
}

# Classes whose PUBLIC methods must all have at least a one-line docstring.
DOCUMENTED_CLASSES = [LeaveService, PolicyAnswerer, Planner, LeaveFlow, Orchestrator, GroqLLM,
                      SessionRepository, LeaveRepository, EmployeeDirectory, BM25Retriever, Database,
                      ApiClient]


class DocstringTests(unittest.TestCase):
    def test_every_tool_has_a_complete_docstring(self):
        for name, fn in TOOLS.items():
            doc = inspect.getdoc(fn) or ""
            with self.subTest(tool=name):
                self.assertTrue(doc, f"tool {name} has no docstring")
                self.assertIn(f"Tool `{name}`", doc, f"{name}: first line should name the tool")
                self.assertIn("Args:", doc, f"{name}: document the arguments")
                self.assertIn("Returns:", doc, f"{name}: document the return value")
                self.assertIn("Raises:", doc, f"{name}: document the errors")
                self.assertIn("Side effects:", doc, f"{name}: say whether it reads or writes data")

    def test_public_methods_and_classes_have_docstrings(self):
        for cls in DOCUMENTED_CLASSES:
            with self.subTest(cls=cls.__name__):
                self.assertTrue(inspect.getdoc(cls), f"{cls.__name__} has no class docstring")
            for name, member in inspect.getmembers(cls, inspect.isfunction):
                if name.startswith("_"):
                    continue
                with self.subTest(method=f"{cls.__name__}.{name}"):
                    self.assertTrue(inspect.getdoc(member), f"{cls.__name__}.{name} has no docstring")

    def test_every_module_class_and_function_has_a_docstring(self):
        """Scans the source, so a new tool or helper cannot be added without a docstring."""
        root = Path(__file__).resolve().parent.parent
        files = [f for folder in ("app", "ui", "scripts") for f in (root / folder).rglob("*.py")]
        self.assertGreater(len(files), 20)
        missing = []
        for path in files:
            source = path.read_text(encoding="utf-8")
            if not source.strip():
                continue  # empty __init__.py
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    if not ast.get_docstring(node):
                        missing.append(f"{path.relative_to(root)}:{getattr(node, 'name', '<module>')}")
        self.assertEqual(sorted(missing), [])

    def test_business_rule_entrypoint_is_documented(self):
        self.assertIn("Returns:", inspect.getdoc(rules.validate) or "")

    @unittest.skipUnless(importlib.util.find_spec("fastapi"), "fastapi not installed")
    def test_api_handlers_have_docstrings(self):
        from app.api import routes
        for name, fn in inspect.getmembers(routes, inspect.isfunction):
            if fn.__module__ == routes.__name__:
                with self.subTest(handler=name):
                    self.assertTrue(inspect.getdoc(fn), f"route handler {name} has no docstring")
```
### `tests/live/test_live_groq.py`
```python
"""OPTIONAL end-to-end checks against the REAL Groq model (and Langfuse if keys are set).
Run with:  GROQ_API_KEY=... python -m unittest tests.live.test_live_groq -v
Skipped automatically when no key is configured. LLM output varies, so assertions are deliberately loose."""
import os
import unittest

from tests.helpers import AppTestCase

KEY = os.getenv("GROQ_API_KEY")


@unittest.skipUnless(KEY, "GROQ_API_KEY not set")
class LiveGroqTests(AppTestCase):
    def setUp(self):
        super().setUp()
        import dataclasses
        self.settings = dataclasses.replace(self.settings, groq_api_key=KEY)
        from app.container import build_container
        from tests.helpers import TODAY
        self.container = build_container(self.settings, None, today_fn=lambda: TODAY)
        self.addCleanup(self.container.close)
        self.orch = self.container.orchestrator

    def test_scenario_1(self):
        r = self.chat("l1", "I'm E101. What is the sick leave carry-forward rule, and how many sick leaves do I have left?")
        self.assertIn("leave_policy.md", r.reply)
        self.assertIn("Sick: 8", r.reply)

    def test_scenario_2(self):
        r = self.chat("l2", "Can I work from abroad, what are the December holidays, and what is the CEO's salary?")
        self.assertIn("wfh_policy.md", r.reply)
        self.assertIn("holiday_calendar.md", r.reply)
        self.assertIn("isn't available", r.reply)

    def test_scenarios_3_4_5(self):
        r = self.chat("l3", "I'm E101. Check my leave balance and apply for 3 days of sick leave starting next Monday.")
        self.assertIn("PENDING_MEDICAL_DOC_REVIEW", r.reply)
        r = self.chat("l3", "Actually, make it 2 days instead.")
        self.assertNotIn("PENDING_MEDICAL", r.reply)
        self.assertEqual(self.chat("l3", "Confirm").record.status, "SUBMITTED")
        self.assertIn("available", self.chat("l5", "I'm E101, apply for 50 days of casual leave.").reply)
```

---

## 7. How each requirement maps to code (quick reference for review/demo)

| Requirement | File / function |
|---|---|
| Multi-intent detection | `agent/planner.py::Planner.plan`, `agent/models.py::Plan.from_llm` |
| Read-only first, write last | `agent/orchestrator.py::_run` (loop) → `_write_flow` |
| Policy answers + citations | `rag/answerer.py::PolicyAnswerer.answer`, `rag/chunker.py::Chunk.citation` |
| Refusal when not in KB | `answerer.py` (score floor, `answerable`, empty text) + `formatter.policy_answer` |
| Business rules | `domain/rules.py::validate` |
| Date resolution ("next Monday") | `domain/parsing.py::parse_date_text` |
| Slots across turns | `agent/leave_flow.py::update_draft`, `models.py::DraftLeave`, `storage/session_repo.py` |
| Explicit confirmation | `leave_flow.py::confirm` + `models.py::fingerprint` |
| Change invalidates confirmation | `leave_flow.py::update_draft` → `invalidate_confirmation()` |
| Cancel creates nothing | `leave_flow.py::cancel` |
| Duplicate prevention | `rules.DUPLICATE_REQUEST` + `UNIQUE` constraint in `storage/db.py` |
| Persistence across restart | `storage/db.py`, `storage/leave_repo.py`, `storage/session_repo.py` |
| Concurrent submits | `leave_repo.lock_employee`, `tests/test_postgres.py` |
| Chat UI | `ui/streamlit_app.py`, `ui/api_client.py` |
| Session isolation | `session_repo.py` (all rows keyed by `session_id`) + `orchestrator._lock` |
| Graceful failures | `orchestrator._safe` (per-intent), the write-flow boundary in `_run`, `orchestrator.handle_turn` (catch-all), `api/routes.py` (`try/except` per handler), `llm/client.py::LLMError`, `formatter.llm_down` / `tool_error` |
| Logging | named loggers: `api`, `agent.orchestrator`, `agent.planner`, `domain.leave_service`, `rag.answerer`, `llm.client` |
| Conversation history | `GET /sessions/{id}/messages` → `session_repo.recent_messages` |
| Tool documentation | docstrings on every tool in `leave_service.py` / `answerer.py`, enforced by `tests/test_docstrings.py` |
| Langfuse | `observability.py`, `@observe` on turn / planner / rag / tools, `llm/client.py` (drop-in) |
| Tests | `tests/` (see §6) |

---

## 8. Design decisions (good talking points)

1. **LLM describes, code decides.** The planner only returns JSON intents; dates, validation, confirmation and persistence are deterministic Python. A bad generation can never trigger a write — unknown or malformed intents are dropped in `Plan.from_llm`.
2. **Writes are gated three times.** (a) `confirm` only acts on `AWAITING_CONFIRMATION`, (b) the fingerprint must match the summary the user saw, (c) `submit_leave` takes a per-employee advisory lock and re-validates inside the transaction, with a DB `UNIQUE` constraint as the last line of defence against races.
3. **Rules run on partial drafts.** "Apply for 50 days of casual leave" is rejected before the assistant asks for a date. The offending field is dropped and re-asked, so the user is never stuck in a failing state.
4. **The LLM never computes dates.** It copies "next Monday"; `parse_date_text` resolves it against an injected, timezone-aware clock. The confirmation summary always prints weekday + date so a wrong interpretation is visible.
5. **BM25 instead of a vector DB.** ~35 KB of structured text. Heading-aware chunks + BM25 are instant, deterministic and offline. `BM25Retriever.search()` is the seam to swap in embeddings or Chroma later.
6. **Layered refusal.** Score floor (no LLM call, so "CEO salary" cannot be hallucinated) → prompt-level `answerable:false` → empty answers rejected → invented `source_ids` discarded (falls back to a real chunk; an answer is never uncited).
7. **Fast path for confirm/cancel.** Works even when Groq is down or rate-limited and removes an LLM misclassification risk from the most sensitive step.
8. **Balance = allotment − days in active requests**, computed from PostgreSQL, so `employees.json` stays read-only and a second request cannot exceed what remains.
9. **Partial success.** A failing policy answer or missing leave detail never blocks the other intents in the same message.
10. **Dependency injection.** `build_container(settings, llm, today_fn)` allows tests without an API key, a fixed clock, and swapping the LLM provider.
11. **Core is plain dataclasses/stdlib**; pydantic exists only at the HTTP boundary. Fewer moving parts, easier to test.
12. **Three error boundaries (lesson from Task 1).** Per-intent (`_safe`) → per-turn catch-all → per-HTTP-handler `try/except`. Failures are logged with tracebacks server-side and never shown to the user. A failed session *load* aborts the turn instead of saving a blank state over the real one.
13. **Documented tools are a tested contract (lesson from Task 1).** Each tool's docstring states its arguments, return value, errors and side effects, so a reviewer (or a future LLM tool-schema generator) can read the contract without reading the code. `tests/test_docstrings.py` keeps it that way.
14. **Streamlit is only a client.** It calls the same API as any other consumer, so confirmation and validation cannot be bypassed from the UI.
15. **PostgreSQL needs explicit locking.** At the default isolation level two transactions could both pass the balance check; `pg_advisory_xact_lock` serialises writers per employee.

### Known limitations / possible extensions
- No authentication: the employee ID is whatever the user states. In production take it from the authenticated identity.
- Not enforced (outside the 4 business rules): advance-notice periods, probation limits, working-day / holiday counting, leave-year rollover.
- Per-session locks are in-process — run one API worker, or move session locking into PostgreSQL as submit locking already is.
- No schema migration tool (add Alembic before changing tables). The history and leave-request endpoints are unauthenticated.
- Cancelling an **already-submitted** request is reported as unsupported (only pre-confirmation drafts can be cancelled).
- Real LLM accuracy is not covered by the offline tests — add an **eval set** (20–30 utterances → expected intents) and run `tests/live` against Groq.
- Extensions: embeddings + reranker, Langfuse scores/evals and prompt management, streaming replies, Alembic migrations, SSO.

---

## 9. Manual test script (CLI or Streamlit UI, with real Groq)

```text
# Scenario 1
You: I'm E101. What is the sick leave carry-forward rule, and how many sick leaves do I have left?
# Scenario 2 (new session)
You: Can I work from abroad, what are the December holidays, and what is the CEO's salary?
# Scenario 3 (new session)
You: I'm E101. Check my leave balance and apply for 3 days of sick leave starting next Monday.
# Scenario 4 (same session)
You: Actually, make it 2 days instead.
You: Confirm
# Scenario 5 (new session)
You: I'm E101. Apply for 50 days of casual leave.
# Scenario 6: stop the API, start it again, click "New conversation"
You: I'm E101. What's the status of LR-XXXXXXXX?
# Extra edge cases
You: apply 2 sick days next Monday      # duplicate after scenario 4 -> rejected
You: book me a flight to Delhi and what is the hotel limit in Mumbai?   # unsupported + policy
```

HTTP equivalent:
```bash
curl -s localhost:8000/chat -H 'content-type: application/json' \
  -d '{"session_id":"demo1","message":"I am E101, apply for 2 days of sick leave next Monday"}'
curl -s localhost:8000/chat -H 'content-type: application/json' \
  -d '{"session_id":"demo1","message":"confirm"}'
curl -s localhost:8000/leave-requests/LR-XXXXXXXX
curl -s localhost:8000/sessions/demo1/messages        # conversation history (survives restart)
```
Then open Langfuse → Sessions → `demo1` to see the full trace tree from §2.6.

## 10. Delivery checklist

- [ ] Groq key + Langfuse keys in `.env` (`.env.example` contains placeholders only)
- [ ] Policy RAG with citation on every answer; explicit "unavailable" for out-of-KB questions
- [ ] Multi-intent: read-only intents run even when the leave request still needs input
- [ ] Slots collected across turns without re-asking (`employee_id` remembered per session)
- [ ] All business rules enforced deterministically (balance, whole days, no past dates, sick > 2 → pending review, duplicates)
- [ ] Explicit confirmation required; modifying any detail re-validates and re-asks; cancel writes nothing
- [ ] Leave records and session state survive a restart (scenario 6)
- [ ] Streamlit UI works: chat, Confirm / Cancel, reload keeps history, clear error when the API is down
- [ ] Sessions isolated; LLM failure and unexpected errors never expose a traceback
- [ ] Operational logs for routing, tool calls and errors; Langfuse traces visible per session
- [ ] `pytest` green with PostgreSQL running (88 pass, 3 live tests skip without a key); manual run of all 6 acceptance scenarios with real Groq
- [ ] `README.md` committed with the full content from §4.1 (not a one-liner), plus `.env.example`
- [ ] **Every tool has a docstring** (purpose, Args, Returns, Raises, side effects). `tests/test_docstrings.py` passes
- [ ] Every "rejected" test also asserts that **recovery** with valid input works

### Pre-push git hygiene check (Task 1 review: `.pyc` files and `debug_parse.py` were committed)
Run these before every push. Each command must print **nothing**:
```bash
git ls-files | grep -E '__pycache__|\.py[cod]$'          # compiled files tracked?
git ls-files | grep -E '(^|/)(debug_|scratch)'           # debug / scratch scripts tracked?
git ls-files | grep -E '(^|/)\.env$'                      # real secrets tracked?
git ls-files | grep -E '\.(dump|db)$|\.streamlit/secrets\.toml$'   # database dumps / UI secrets tracked?
```
If anything prints, remove it with `git rm --cached <file>`, confirm `.gitignore` covers it, and commit.