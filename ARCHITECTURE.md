# HR Policy & Leave Assistant — Architecture & Technical Design

**Document status:** Approved working architecture; implementation has not started
**Task timeline:** 1–2 days
**Primary focus:** Backend and AI workflow; a simple UI is acceptable
**Data source:** Supplied `task_data/` policy documents and `employees.json`

---

## Approved milestone status

The implementation milestones are renumbered and sequenced as follows:

- **M0 — Repository reconnaissance:** Completed.
- **M1 — Project foundation and configuration:** Completed.
- **M2 — PostgreSQL models, migrations, and seed data:** Completed.
- **M3 — RAG ingestion, retrieval evaluation, and grounded-answer contract:** Completed. Provider-neutral refusal and citation contracts are implemented; no provider is selected.
- **M4 — LangGraph foundation and read-only routing:** Completed. It includes deterministic test classification, read-only policy/balance/status routing, trusted runtime context, and PostgreSQL checkpointer support.
- **M5 — Leave draft, validation, confirmation, and atomic submission:** Pending approval and implementation.
- **M6 — LLM provider/model configuration, intent classification, and grounded answer generation:** Pending a provider decision.
- **M7 — Final FastAPI and LangGraph integration:** Pending. This supersedes/finishes the initial basic FastAPI chat integration and must distinguish session resolution, graph invocation/resume, and leave confirmation responses.
- **M8 — End-to-end acceptance, recovery, concurrency, and reliability testing:** Pending.
- **M9 — Streamlit UI and project documentation:** Pending.

The existing basic FastAPI integration in M1/M4 is not the final M7 integration. M7 will add complete graph resume behavior and typed end-to-end chat integration.

## 1. Project objective

Build a conversational HR Policy & Leave Assistant that can:

1. Answer employee questions from five supplied HR Markdown policy documents, with verifiable source citations.
2. Retrieve an employee's leave balances.
3. Collect and validate leave applications across multiple turns.
4. Require explicit confirmation before creating a leave record.
5. Retrieve the status of submitted leave requests.
6. Handle multiple intents in one message without allowing an incomplete or unsupported intent to block valid read-only intents.

The implementation must use free-tier or local models/tools where possible, persist submitted leave records across restarts, isolate conversation sessions, handle failures safely, and include automated tests.

## 2. Agreed architecture decisions

| Area | Decision |
|---|---|
| Overall architecture | LangGraph-based workflow architecture (Approach B) |
| Backend | FastAPI |
| Workflow orchestration | One main LangGraph `StateGraph`; no multi-agent system initially |
| Intent detection | Rule-assisted LLM classification with structured output and Pydantic validation |
| Multi-intent execution | Parallelize independent read-only intents; process leave writes sequentially |
| RAG | Structure-aware hybrid RAG |
| Chunking | Markdown/header-aware hierarchical splitting; recursive splitting only for oversized sections |
| Embedding model | `BAAI/bge-small-en-v1.5` as the laptop-friendly baseline; benchmark `Qwen3-Embedding-0.6B` as an optional experiment |
| Vector store | Persistent local Chroma |
| Keyword search | BM25 |
| Hybrid fusion | Reciprocal Rank Fusion (RRF) |
| Reranking | Not in the initial implementation |
| Business database | PostgreSQL |
| ORM / migrations | SQLAlchemy 2.x / Alembic |
| Graph persistence | LangGraph PostgreSQL checkpointer, preferably `AsyncPostgresSaver` for an async FastAPI stack |
| UI | Streamlit or another minimal UI; not a core architectural dependency |
| Testing | Pytest, API/integration tests, graph workflow tests, and a small manually verified RAG evaluation set |
| Logging | Structured Python logging; Langfuse optional, not required for the first version |

### 2.1 Laptop-aware model decision

The development laptop has an Intel Core i5-1135G7, 8 GB RAM, and integrated Intel Iris Xe graphics. Use CPU-friendly, low-memory components by default. `BAAI/bge-small-en-v1.5` is the preferred initial embedding baseline. Qwen3-Embedding-0.6B is open-weight and can be evaluated locally, but its higher memory/runtime cost may be inconvenient on this machine. Do not make Qwen a required runtime dependency unless an actual benchmark demonstrates a worthwhile improvement.

The generation/classification LLM has **not** been finalized. Select a free-tier or local model after comparing tool/function structured-output support, reliability, latency, rate limits, and the available laptop resources. Do not assume a model supports native structured output without verifying it.

## 3. High-level system architecture

```mermaid
flowchart TD
    U[Employee / Streamlit UI] --> API[FastAPI]
    API --> SESSION[Session and Employee Context]
    SESSION --> GRAPH[LangGraph StateGraph]
    GRAPH --> INTENT[Rule-assisted Intent Detection]
    INTENT --> DISPATCH[Intent Dispatcher]
    DISPATCH --> RAG[Policy RAG Node]
    DISPATCH --> BAL[Leave Balance Node]
    DISPATCH --> STATUS[Leave Status Node]
    DISPATCH --> WRITE[Leave Application Workflow]
    RAG --> AGG[Result Aggregation]
    BAL --> AGG
    STATUS --> AGG
    WRITE --> AGG
    AGG --> RESP[Response Builder]
    RESP --> API

    RAG --> CHROMA[(Chroma)]
    RAG --> BM25[BM25 Index]
    BAL --> PG[(PostgreSQL HR Schema)]
    STATUS --> PG
    WRITE --> PG
    GRAPH --> CHECKPOINT[LangGraph PostgreSQL Checkpointer]
    CHECKPOINT --> PG
```

### 3.1 Responsibility boundaries

- **FastAPI:** validates the HTTP request, resolves the session, supplies trusted employee context, invokes/resumes the graph, and shapes the API response.
- **LangGraph:** routes intents, manages conversational state, coordinates nodes, handles the confirmation interrupt, and resumes from checkpoints.
- **LLM:** interprets natural language, proposes structured intents/slot values, and generates grounded policy responses. It does not enforce business rules or perform database writes directly.
- **Python business services:** validate leave rules, calculate status, manage balances, enforce duplicate/idempotency checks, and perform transactions.
- **RAG service:** ingests policy documents, retrieves evidence, checks sufficiency, generates an answer from evidence, and validates citations.
- **PostgreSQL:** source of truth for employee, balance, session mapping, leave-request, and reservation records. LangGraph checkpoints are persistence for workflow state, not proof of a committed business transaction.

## 4. LangGraph workflow design

### 4.1 Main graph nodes

| Node / operation | Responsibility | LLM? |
|---|---|---|
| `classify_intents` | Identify one or more intents and candidate slots in structured form | Yes |
| `resolve_pending_action` | Interpret confirm/modify/cancel against the actual graph state when a draft/interrupt exists | Rules first; LLM only for ambiguous natural language |
| `validate_intent_output` | Validate and normalize model output with Pydantic and Python | No |
| `dispatch_intents` | Route read-only tasks and leave write workflow | No |
| `policy_qa` | Call RAG service and return answer plus source metadata | RAG generation uses LLM |
| `get_leave_balance` | Read employee balances | No |
| `get_leave_status` | Read only the current employee's request status | No |
| `handle_unsupported` | Return a safe unsupported-scope result | No |
| `aggregate_read_results` | Merge independent intent results in original request order | No |
| `prepare_leave_request` | Merge newly extracted details with the active draft | Usually no; extraction may use classifier output |
| `check_missing_fields` | Identify missing required slots | No |
| `validate_leave_request` | Apply deterministic business rules | No |
| `build_confirmation_summary` | Produce a summary from validated data | No |
| `await_confirmation` | Pause using LangGraph `interrupt()` | No |
| `handle_confirmation` | Route confirm/modify/cancel; invalidate old confirmation on modification | Rules first |
| `submit_leave_request` | Call the transactional leave service | No |
| `compose_response` | Present combined results and next action | Prefer deterministic templates |

A single graph is sufficient for this task. Do not create multiple autonomous agents or subgraphs unless a demonstrated requirement justifies them.

### 4.2 Two-stage multi-intent execution

**Stage A — read-only operations:** policy questions, leave-balance lookups, leave-status lookups, and unsupported-intent responses. Independent tasks can be dynamically dispatched in parallel using LangGraph `Send`.

**Stage B — write workflow:** prepare/continue the single active leave draft, ask for missing fields, validate, request confirmation, and submit only after confirmation. This stage is sequential.

The graph must aggregate Stage A results even when the write workflow has missing details, fails validation, or is waiting for confirmation. Results should preserve the user's original intent order, not task completion order.

### 4.3 Intent types

Initial intent taxonomy:

- `POLICY_QUESTION`
- `CHECK_LEAVE_BALANCE`
- `APPLY_LEAVE`
- `CHECK_LEAVE_STATUS`
- `CONFIRM_PENDING_LEAVE`
- `MODIFY_PENDING_LEAVE`
- `CANCEL_PENDING_LEAVE`
- `UNSUPPORTED_ACTION`

An unavailable fact (for example, a CEO salary not contained in the supplied knowledge base) is not a reason to fabricate or infer. It should be marked unavailable from the supplied sources. Do not claim that information is confidential unless a supplied policy explicitly says so.

### 4.4 Rule-assisted classification

- Use the LLM for natural-language interpretation and structured extraction of all intents in the current message.
- Use Pydantic schemas to validate model output before routing.
- Resolve confirmation/cancellation using pending graph state; a bare “yes” only confirms when the graph is actually awaiting confirmation.
- Prefer deterministic parsing for simple control responses and date normalization where practical.
- If output is invalid or ambiguous, retry once where appropriate, then ask a focused clarification. Never execute an unvalidated action.
- Limit model context to the current message plus only the relevant conversation context. Keep the structured leave draft as the source of truth for collected slots.

## 5. LangGraph state design

Use a typed `State` (for example, `TypedDict` with annotated reducers) and a separate runtime `context_schema` for trusted dependencies and identity.

### 5.1 Proposed state fields

| Field | Purpose | Update strategy |
|---|---|---|
| `messages` | Bounded recent chat history | `add_messages` or equivalent message reducer |
| `current_user_message` | Current turn input | Replace each turn |
| `current_turn_id` | Trace/correlation identifier | Replace each turn |
| `detected_intents` | Structured intents with stable IDs and sequence numbers | Replace each turn |
| `intent_results` | Per-intent results keyed by `intent_id` | Custom merge reducer; avoid lost parallel updates |
| `pending_leave` | Single active unsubmitted draft | Controlled replacement/update |
| `missing_fields` | Required values not yet collected | Replace after draft evaluation |
| `validation_result` | Deterministic validation details | Replace after validation |
| `confirmation_state` | Status and version being confirmed | Controlled replacement |
| `submission_result` | Request code/ID and persisted status | Replace after submission |
| `errors` | Sanitized turn-level errors | Append/merge with a bounded policy |
| `final_response` | User-facing answer | Replace each turn |

### 5.2 Runtime context

Keep trusted identity and dependencies outside user-editable message data. Runtime context should include verified `employee_id`, session/thread metadata, and service dependencies as appropriate. Never trust an employee ID generated by the LLM or typed into an ordinary chat message as authorization.

### 5.3 Pending leave draft

Allow **one active unsubmitted leave draft per conversation session**. If another application is requested while a draft is active, ask whether the user wants to modify/cancel the existing draft before starting another. Different sessions remain isolated, even for the same employee.

Draft fields should include a UUID `draft_id`, leave type, start date, requested days, draft version, collected slots, validation result/version, and confirmation state. Modifying any field increments the draft version and clears the old validation/confirmation.

### 5.4 Reducers and turn reset

- Use message-aware merging for `messages`.
- Merge `intent_results` by stable intent ID so parallel nodes do not overwrite each other's results.
- Append or safely merge `errors`.
- Replace single-owner fields such as `validation_result`, `confirmation_state`, and `submission_result`.
- Explicitly reset per-turn fields at the start of a new turn. Do not clear a pending leave draft or its required context unless it is submitted or cancelled.
- Bound conversation history; structured state carries important leave details, so the entire history need not be sent to every LLM call.

## 6. RAG architecture

### 6.1 Source documents

Index only the five supplied HR policy Markdown documents:

- `leave_policy.md`
- `wfh_policy.md`
- `holiday_calendar.md`
- `travel_and_expense_policy.md`
- `benefits_and_workplace_policy.md`

`employees.json` is operational employee data and must not be embedded into the policy vector store.

### 6.2 Ingestion pipeline

1. Load Markdown while preserving source filename and heading structure.
2. Extract document-level metadata when available (document ID, title, version, effective date, owner). Do not invent missing metadata; mark it unknown or derive only a stable internal source key.
3. Split primarily by Markdown H2/H3 headings.
4. Preserve tables with their headers; if a table is too large, split by rows and repeat the column headers in each chunk.
5. Keep each FAQ question with its answer.
6. Keep related bullet lists together.
7. Apply recursive splitting only to oversized sections, preferring heading/paragraph/list/sentence boundaries.
8. Attach metadata to every chunk: `source_file`, `document_id` or stable source key, `document_title`, available `document_version`, available `effective_date`, `section_path`, and `chunk_id`.
9. Embed chunks and persist them in Chroma; build a BM25 index from the same chunk corpus.
10. Track source file hashes so changed files can be re-indexed without needlessly processing unchanged documents.

### 6.3 Chunking starting configuration

- Target chunk size: approximately 300–400 tokens.
- Soft maximum: approximately 450 tokens before secondary splitting.
- Overlap: approximately 40 tokens only when a long section must be divided; do not blindly overlap independent short sections.
- Tables: preserve header and row meaning.
- FAQs: one question-answer pair per chunk.

These are starting values to evaluate, not universal constants. Ensure the chosen embedding model's maximum sequence length is not exceeded.

### 6.4 Embedding and storage

- Initial embedding baseline: `BAAI/bge-small-en-v1.5`, local CPU inference, small batches.
- Optional benchmark: `Qwen3-Embedding-0.6B` if memory and latency are acceptable.
- Chroma: persistent local storage under a project data directory, outside source-controlled generated artifacts as appropriate.
- Use exactly the same embedding model and dimensions for document and query embeddings. Changing the model/dimension requires rebuilding the collection.
- Never use employee balances or leave records as policy RAG content.

### 6.5 Hybrid retrieval

1. Prepare a standalone policy query using only relevant context for follow-up questions.
2. Run dense retrieval from Chroma and lexical retrieval from BM25.
3. Retrieve a small candidate set from each path (initially up to five each).
4. Combine rankings using Reciprocal Rank Fusion (RRF).
5. Remove duplicate chunks and keep approximately 4–6 useful chunks for the answer prompt, subject to token limits.
6. Apply a relevance/evidence sufficiency check. Do not force an answer from weak matches.
7. No separate reranker in the first implementation.

### 6.6 Grounded generation and citation validation

- The answer generator must be instructed to use only supplied retrieved evidence.
- If the knowledge base does not support the requested fact, explicitly state that it is unavailable in the provided policies.
- Preserve source labels such as `[S1]`, `[S2]` in the prompt and map them to retrieved metadata in Python.
- Validate every returned source label against the actual retrieved set. Do not display fabricated filenames, section names, versions, page numbers, or URLs.
- A policy answer must include at least one valid citation for factual policy claims. If citation validation fails, retry safely or return a controlled error/refusal.
- Handle multiple policy questions independently and aggregate answers with their respective citations.

### 6.7 RAG evaluation

Create 20–30 manually verified questions spanning direct facts, exact numerical limits, holidays/dates, semantic paraphrases, multi-document questions, follow-ups, and unsupported facts. Evaluate retrieval relevance (Precision@K/Recall@K), answer correctness, citation correctness, groundedness, and refusal accuracy. Use the same questions to benchmark BGE and optional Qwen embeddings.

## 7. Leave application workflow

### 7.1 Supported initial transactional leave types

The supplied employee file contains balances for annual, sick, and casual leave. The initial transactional application workflow should support only those balance-backed types. Other policy leave categories can be answered by RAG, but must not be submitted unless a balance/eligibility source is defined.

### 7.2 Required input fields

- `employee_id`: from trusted session/runtime context, never from the LLM.
- `leave_type`: annual, sick, or casual.
- `start_date`: valid normalized date.
- `days`: positive whole number.

Use Pydantic to validate the extracted structure. Date calculations must use a configured company timezone and an injected/testable current-date provider where practical.

### 7.3 Mandatory task rules

The task brief explicitly requires:

1. Requested `days` must be a positive whole number.
2. Requested days cannot exceed the employee's available balance for that leave type.
3. `start_date` must be valid and cannot be in the past.
4. Sick leave requests for more than two consecutive days must be saved with status `PENDING_MEDICAL_DOC_REVIEW`; all other valid requests are saved as `SUBMITTED`.
5. Duplicate requests for the same employee, leave type, and start date must be prevented and clearly rejected.
6. Explicit user confirmation is required before creating any leave record.
7. Modifying any detail after a confirmation summary invalidates the prior confirmation; revalidate and request fresh confirmation.
8. Cancelling before confirmation creates no leave record.

### 7.4 Policy rules and unresolved interpretation

The supplied leave policy contains additional conditions (for example, notice, probation, consecutive working-day, carry-forward, and documentation conditions). Do not silently add these to the transaction validator if the supplied employee/calendar data cannot support them. Keep policy Q&A grounded in the document. Implement additional transactional rules only when their inputs and exact interpretation are available and agreed.

**Explicit ambiguity to resolve before coding:** the task brief says “more than 2 consecutive days” for the sick-leave status threshold, while the policy wording may refer to consecutive working days. Confirm which count the evaluator expects. Until resolved, the exact task acceptance rule is the minimum required baseline; do not invent holiday/weekend behavior. Also confirm the intended meaning of `days` for balance reservation (calendar vs working days) and any holiday treatment before implementing nontrivial date arithmetic.

### 7.5 Validation stages

- Schema validation: required fields, types, positive integer, supported leave type.
- Date validation: valid date and not in the past.
- Balance validation: requested amount is within available balance.
- Duplicate validation: exact employee + leave type + start date.
- Status calculation: deterministic Python function; sick leave threshold follows the agreed counting definition.
- Additional policy validation: separate and only enabled when supported by available inputs.

### 7.6 Confirmation lifecycle

1. Collect the minimum required fields across turns.
2. Validate deterministically.
3. Calculate the resulting status.
4. Build a clear confirmation summary using validated values.
5. Store the version that is being confirmed.
6. Pause with LangGraph `interrupt()`; no external write may happen before the interrupt.
7. On resume, accept confirm/modify/cancel only in the correct pending state.
8. On modification: increment draft version, clear previous validation/confirmation, revalidate, and request fresh confirmation.
9. On cancel: discard the unsubmitted draft; create no leave row and no reservation.
10. On confirm: perform final validation and submit transactionally.

LangGraph nodes containing `interrupt()` can be re-executed on resume. Keep side effects after the interrupt and make submission idempotent.

### 7.7 Balance reservation policy

**Approved decision:** reserve the requested balance immediately after explicit confirmation and successful submission.

For a request of 3 days when 8 days are available:

- available: 8 → 5
- reserved: 0 → 3
- used: remains 0

The current assignment does not require an approval/rejection workflow. Keep reservation states extensible (`ACTIVE`, `RELEASED`, `CONSUMED`) so later approval can convert reserved to used and later rejection/cancellation can release reserved days. Do not implement a full approval subsystem in the initial scope.

## 8. PostgreSQL database architecture

### 8.1 Database and schema

- Database: `hr_assistant`
- Application-owned schema: `hr`
- SQLAlchemy 2.x for application tables.
- Alembic for application schema migrations.
- LangGraph PostgreSQL checkpointer tables managed only by the checkpointer's documented setup/migration mechanism. Keep them logically separate from HR business tables; use a separate PostgreSQL schema if supported and verified for the installed version, otherwise keep the package-managed tables in their configured namespace. Do not edit internal checkpoint tables through HR repositories or Alembic.

### 8.2 Application tables

#### `hr.employees`

- `employee_id` PK (VARCHAR)
- `name`
- `department`
- `is_active`
- `created_at`, `updated_at`

#### `hr.employee_leave_balances`

- `employee_id` FK to employees
- `leave_type` (annual/sick/casual initially)
- `opening_balance_days`
- `available_days`
- `reserved_days`
- `used_days`
- `updated_at`
- Composite PK: (`employee_id`, `leave_type`)
- Nonnegative checks for all balance values.
- For the simple initial ledger, enforce `opening_balance_days = available_days + reserved_days + used_days`; revisit if adjustments/accrual/carry-forward are introduced.

#### `hr.conversation_sessions`

- `session_id` UUID PK
- `employee_id` FK
- `thread_id` unique
- `is_active`
- `created_at`, `updated_at`
- Session mapping is the trusted bridge between a client session and employee context.

#### `hr.leave_requests`

- `request_id` UUID PK
- `request_code` unique human-readable identifier
- `draft_id` unique
- `employee_id` FK
- `leave_type`
- `start_date`
- `days` positive integer
- `status` (initially `SUBMITTED` or `PENDING_MEDICAL_DOC_REVIEW`)
- `draft_version`
- `idempotency_key` unique
- `created_at`
- Unique constraint on (`employee_id`, `leave_type`, `start_date`) to enforce the exact duplicate rule.

#### `hr.leave_balance_reservations`

- `reservation_id` UUID PK
- `request_id` unique FK to leave_requests
- (`employee_id`, `leave_type`) composite FK to employee_leave_balances
- `reserved_days` positive integer
- `status` (`ACTIVE`, `RELEASED`, `CONSUMED`)
- `created_at`, `updated_at`

Use `TIMESTAMPTZ` for event timestamps. Use database constraints as the final guard, not only Python checks.

### 8.3 Transaction boundary and concurrency

Submission must be one PostgreSQL transaction:

1. Verify the confirmed draft ID and version.
2. Lock the relevant employee/leave balance row using `SELECT ... FOR UPDATE`.
3. Check the idempotency key; if an equivalent submission already committed, return that existing result.
4. Check current balance.
5. Check duplicate employee + leave type + start date.
6. Insert leave request.
7. Insert reservation.
8. Update available and reserved balance values.
9. Commit.

Any failure rolls back all changes. Never hold a database transaction/row lock while waiting for an LLM call or a user interrupt.

Serialize simultaneous work for the same LangGraph `thread_id`. For multiple FastAPI workers, do not rely only on an in-process Python lock; use a PostgreSQL-backed lock/lease or another shared coordination mechanism. Keep the locking interval short.

### 8.4 Initial data seeding

Seed employees and annual/sick/casual balances from the supplied `employees.json`. Make seeding idempotent (safe to rerun) and do not overwrite balances that have already been modified by real application transactions. Keep the original JSON as a source fixture, not a runtime authorization source.

### 8.5 LangGraph checkpointing

Use the LangGraph PostgreSQL checkpointer, preferably `AsyncPostgresSaver` with the async FastAPI stack. Initialize it through its supported setup method. Use the `thread_id` mapped from `conversation_sessions`. The HR business database remains the source of truth for submitted records and balances; checkpoints restore conversation/workflow state only.

## 9. FastAPI API design

Initial endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/v1/sessions` | Create a demo employee session and LangGraph thread mapping |
| `POST` | `/api/v1/sessions/{session_id}/messages` | Send a message or resume a pending graph interrupt |
| `GET` | `/health` | Basic process health |
| `GET` | `/health/ready` | Readiness check for required dependencies |

### 9.1 Session creation

A development-only request may accept `employee_id`, verify it exists, then create UUID `session_id` and unique `thread_id`. This is not production authentication. In production, identity must come from a verified login/session token, not arbitrary client input.

### 9.2 Chat endpoint

Request: `message` (nonempty, bounded length). Resolve `session_id` from the URL, load its employee/thread mapping, build trusted graph runtime context, and invoke or resume the graph. Do not allow callers to submit `employee_id`, `thread_id`, or internal graph state as trusted values in chat payloads.

Response should contain:

- `session_id`
- `status` (for example `completed`, `awaiting_user_input`, `validation_failed`)
- `assistant_message`
- `intent_results` with safe, typed fields
- optional `pending_action` summary (not raw graph state)
- citations where policy answers are included

### 9.3 HTTP error mapping

- 404: unknown session/request resource.
- 409: inactive session or conflicting in-flight operation for the same session.
- 422: invalid API payload.
- 503: required database or service unavailable.
- 500: unexpected internal failure, with a safe public message.

Business validation failures (for example, insufficient leave balance or unsupported policy information) should normally be represented as a successful conversational response, not as HTTP server errors.

### 9.4 Service layer

- `SessionService`
- `ConversationService`
- `GraphService`
- `EmployeeService`
- `LeaveService`
- `RAGService`

FastAPI route functions should remain thin. Use dependency injection for configuration and service lifecycles. Do not share one SQLAlchemy `AsyncSession` concurrently across parallel graph nodes; obtain appropriately scoped sessions for each independent DB operation.

## 10. Error handling, security, and observability

- LLM transient failure: bounded retry (initially one retry), then a controlled clarification/error; never execute unvalidated output.
- Invalid structured output: Pydantic validation, bounded retry, then clarification.
- RAG no evidence: explicit refusal/unavailable response.
- Chroma/BM25 failure: return a controlled policy-service failure; other independent intents may still complete.
- PostgreSQL failure: do not report leave submission as successful; do not update balance outside the transaction.
- Checkpoint failure: do not claim workflow state was persisted; surface a safe error and log details.
- Duplicate or repeated submission: idempotently return existing record where it is the same submission, otherwise reject the duplicate per business rule.
- Same-thread concurrency: serialize or return 409.
- Employee data access: all reads and writes scoped by trusted employee ID.
- Do not expose raw tracebacks, SQL, secrets, connection strings, prompt secrets, or other employee records.
- Use structured logs with session ID, turn ID, intent ID, node, event and outcome; avoid logging sensitive content by default.
- Langfuse tracing is optional; do not make it a critical dependency.

## 11. Testing strategy

### 11.1 Test layers

1. Unit tests: Pydantic schemas, date normalization, balance validation, status calculation, RRF/citation validation, duplicate logic.
2. Integration tests: PostgreSQL repositories/transactions, Chroma retrieval, ingestion, employee seeding, checkpointer setup.
3. Graph tests: intent fan-out, reducers, per-turn reset, draft collection, interrupt/resume, modification invalidation, cancellation, partial intent failure.
4. API tests: session creation, chat, status handling, errors, employee isolation.
5. End-to-end acceptance tests: all six original task scenarios.

Use a dedicated test PostgreSQL database/schema and disposable Chroma directory. Do not run tests against production data.

### 11.2 Mandatory acceptance scenarios

| # | Scenario | Expected outcome |
|---:|---|---|
| 1 | Sick leave carry-forward question + sick balance | Grounded policy answer with source citation and balance lookup |
| 2 | Work-abroad question + December holidays + CEO salary | First two answered with citations; salary explicitly unavailable in supplied KB, no fabrication |
| 3 | Balance check + 3-day sick application | Balance returned; validation and resulting medical-review status; explicit confirmation requested |
| 4 | Change 3 days to 2 days, then confirm | Old confirmation invalidated; request revalidated; saved only after fresh confirmation; status `SUBMITTED` |
| 5 | Apply for 50 days casual leave | Deterministically rejected before confirmation |
| 6 | Restart and check submitted request | Persisted leave request/status is retrievable after restart |

### 11.3 Additional reliability tests

- Two sessions competing for the same available balance.
- Duplicate request from separate sessions.
- Retry after transaction committed but before graph checkpoint advanced.
- Restart while waiting at confirmation interrupt.
- Modify/cancel a pending draft.
- Cross-employee session access attempt.
- Invalid LLM output and LLM outage.
- No relevant RAG evidence and citation mismatch.
- One parallel read intent fails while another succeeds.

## 12. Proposed repository structure

```text
hr-policy-leave-assistant/
├── AGENTS.md
├── README.md
├── .env.example
├── pyproject.toml              # or requirements.txt; choose one dependency strategy
├── alembic.ini
├── alembic/
│   ├── env.py
│   └── versions/
├── app/
│   ├── main.py
│   ├── api/
│   │   ├── dependencies.py
│   │   ├── routes/
│   │   │   ├── sessions.py
│   │   │   ├── chat.py
│   │   │   └── health.py
│   │   └── schemas/
│   ├── core/
│   │   ├── config.py
│   │   └── logging.py
│   ├── database/
│   │   ├── connection.py
│   │   ├── base.py
│   │   ├── models/
│   │   └── repositories/
│   ├── graph/
│   │   ├── state.py
│   │   ├── workflow.py
│   │   ├── routers/
│   │   └── nodes/
│   ├── rag/
│   │   ├── ingestion.py
│   │   ├── chunking.py
│   │   ├── embeddings.py
│   │   ├── vector_store.py
│   │   ├── keyword_retriever.py
│   │   ├── hybrid_retriever.py
│   │   ├── answer_generator.py
│   │   └── citation_validator.py
│   ├── schemas/
│   └── services/
├── task_data/
│   ├── employees.json
│   └── policies/
├── data/                        # generated; normally gitignored
│   └── vector_store/
├── scripts/
│   ├── ingest_policies.py
│   └── seed_employees.py
└── tests/
    ├── unit/
    ├── integration/
    ├── graph/
    └── e2e/
```

This is a proposed layout, not a requirement to create every file in one pass. Codex should inspect the actual repository first and adapt without unnecessary restructuring.

## 13. Open decisions to resolve during implementation planning

These items were not fully finalized and must not be silently guessed:

1. **Generation/classification LLM:** choose a free-tier or local model after checking structured-output/tool-call support, limits, latency, and laptop capacity.
2. **Sick-leave day counting:** task brief says more than two consecutive days; policy wording may refer to consecutive working days. Confirm evaluator expectation and implement one explicit interpretation.
3. **Meaning of `days`:** confirm calendar days versus working days for reservation and balance validation, including treatment of public holidays. Do not invent a holiday rule.
4. **Additional policy enforcement:** decide whether to enforce notice, probation, carry-forward and other policy conditions transactionally. Some require employee or calendar data absent from the initial dataset.
5. **Authentication:** current employee-ID session binding is demo-only. Do not describe it as production-grade authentication.
6. **UI choice:** Streamlit is suggested but optional; keep the backend independently testable.
7. **Deployment:** not required by the original task; local reproducible setup is sufficient unless later requested.

## 14. Implementation order and scope control

Approved milestone sequence:

- **M0 — Repository reconnaissance:** Read-only plan and repository inspection.
- **M1 — Project foundation:** Project structure, settings, dependencies, basic health endpoints, and tests.
- **M2 — PostgreSQL persistence:** SQLAlchemy models, Alembic, seed data, constraints, and PostgreSQL tests.
- **M3 — RAG:** Policy ingestion, structure-aware chunking, Chroma/BM25/RRF retrieval, evaluation, citations, evidence checks, and refusal contracts.
- **M4 — LangGraph foundation:** Typed graph state, deterministic/provider-neutral classifier interface, read-only routing, trusted runtime context, and checkpoint foundation.
- **M5 — Leave workflow core:** Draft collection across turns, deterministic validation, missing fields, `interrupt()` confirmation/resume, modification/cancellation, atomic balance reservation, duplicate prevention, and idempotency.
- **M6 — LLM integration:** Select and configure the approved provider/model, implement production intent classification and grounded policy answer generation, validate structured output, and preserve no-direct-write boundaries.
- **M7 — Final FastAPI and LangGraph integration:** Complete chat routing, graph invoke/resume, session/thread identity, leave pending-action responses, cross-session isolation, and same-thread concurrency.
- **M8 — Reliability and acceptance:** End-to-end acceptance scenarios, restart recovery, replay/idempotency, concurrency, partial-failure, LLM failure, RAG failure, and cross-employee tests.
- **M9 — UI and handoff:** Streamlit UI, README/run instructions, environment audit, smoke testing, known limitations, and project handoff. No broadening beyond the approved scope.

Keep the implementation within the assignment's 1–2 day scope. Do not add multi-agent systems, microservices, advanced semantic chunking, a reranker, approval-management portal, or production authentication unless specifically required.

## 15. Definition of done

The project is ready for review when:

- It starts from a fresh environment using documented steps.
- `.env.example` contains placeholders only; no real secrets are committed.
- Policy answers are grounded and have verifiable citations.
- Unsupported policy facts are explicitly unavailable rather than fabricated.
- Multiple intents are processed without blocking independent valid reads.
- Employee balances and leave requests are correctly scoped.
- Required leave rules are deterministic and tested.
- No leave record or reservation is created before explicit confirmation.
- Changes invalidate prior confirmation.
- Cancellation before confirmation creates no record.
- Submission and balance reservation are atomic and idempotent.
- Duplicate applications are prevented at the database level.
- Leave records survive application restart.
- Conversation state is isolated and resumable.
- The six supplied acceptance scenarios pass.
- README, run instructions, dependency configuration, and automated tests are included.

---

**Implementation status:** M0–M4 completed. M5 is the next implementation milestone, subject to approval of the open calendar/day-count decisions before leave arithmetic is implemented.
