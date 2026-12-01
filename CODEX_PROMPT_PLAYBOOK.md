# HR Policy & Leave Assistant — Codex Prompt Playbook

This guide is for implementing the approved architecture with the Codex VS Code extension.

## Approved milestone status

- M0–M4 are completed.
- M5 implements leave draft, validation, confirmation, and atomic submission.
- M6 adds provider/model configuration, intent classification, and grounded answer generation.
- M7 completes final FastAPI and LangGraph integration.
- M8 adds end-to-end acceptance, recovery, concurrency, and reliability testing.
- M9 adds Streamlit UI and project handoff documentation.

The existing FastAPI session/chat/health implementation is basic M1/M4 integration. M7 is the final integration milestone and includes graph resume and leave confirmation behavior.

The prompt numbers below are historical Codex prompts. They must be interpreted
through the approved M0–M9 sequence above, not as a competing sequence:

- Historical Prompt 0–4 correspond to M0–M4.
- Historical Prompt 5 corresponds to M5.
- LLM provider/model and grounded answer integration belong to M6.
- Historical Prompt 6’s basic session/chat work is preserved as completed basic
  FastAPI integration; final graph and leave resume integration belongs to M7.
- Historical Prompt 7 corresponds to M8.
- Historical Prompt 8 corresponds to M9.

## 1. Do I need a prompt for every step?

No. You do not need a new prompt for every line of code or every small action. Give Codex one clear prompt for each **implementation milestone**. Within a milestone, Codex can inspect files, implement the scoped change, run tests, fix issues, and report results.

For a large project, use this loop:

1. Ask Codex to inspect and plan the next milestone without editing files.
2. Review its plan and correct assumptions.
3. Ask Codex to implement only that approved milestone.
4. Ask it to run the relevant tests and report actual evidence.
5. Review the diff yourself.
6. Only then give it the next milestone prompt.

Codex's Plan/Ask-style planning is useful for larger tasks. Its IDE extension can use relevant workspace context, but you should still point it to the project design and state the immediate scope explicitly.

## 2. Files to keep in the repository

Put these documents in the repository root before asking Codex to implement:

- `ARCHITECTURE.md` — copy the approved `HR_Assistant_Architecture.md` into this filename.
- `CODEX_PROMPT_PLAYBOOK.md` — copy this prompt guide if useful.
- `task_data/` — supplied policy files and `employees.json`.

Ask Codex to create or maintain `AGENTS.md` after the repository reconnaissance step. `AGENTS.md` should contain concise, persistent engineering rules: read `ARCHITECTURE.md`, keep changes scoped, never commit secrets, run tests, preserve data boundaries, and stop after each requested milestone.

## 3. Reusable rules for every implementation prompt

Include these expectations in each milestone prompt:

- Read `ARCHITECTURE.md` and relevant `AGENTS.md` instructions first.
- Inspect the existing repository before editing. Do not assume it is empty.
- Work only on the named milestone; do not start the next milestone automatically.
- If a requirement is ambiguous, identify it and ask or document the assumption instead of inventing behavior.
- Keep changes small and consistent with the approved architecture.
- Do not expose secrets or overwrite `.env` files. Never commit real credentials.
- Do not run destructive commands, change remote services, commit, push, or deploy without explicit approval.
- Add or update tests with the code.
- Run relevant format/lint/type checks if configured and the focused tests. Do not claim a test passed unless you actually ran it.
- At the end, report files changed, design choices, commands executed, test results, known limitations, and the exact next milestone. Stop.

## 4. Prompt 0 — Repository reconnaissance (READ ONLY)

```text
We are building the HR Policy & Leave Assistant described in ARCHITECTURE.md.

First, read ARCHITECTURE.md and all applicable AGENTS.md instructions. Inspect the current repository, existing files, Python version, dependency manager, environment configuration, task_data contents, and Git status.

This is a READ-ONLY reconnaissance task. Do not create, edit, delete, install, migrate, or execute destructive operations. Do not implement application code.

Report:
1. What already exists and what is missing.
2. Whether the supplied task_data files match the architecture's expected inputs.
3. Recommended Python/dependency setup based on the current repository.
4. PostgreSQL and local Chroma prerequisites.
5. Any architecture assumptions that must be resolved before coding.
6. A milestone-by-milestone implementation plan that preserves the 1–2 day task scope.

Do not begin implementation. Stop after presenting the plan for review.
```

## 5. Prompt 1 — Project foundation and configuration

```text
Implement only Milestone 1 from ARCHITECTURE.md: project foundation and configuration.

Before editing, summarize the exact files you intend to add or change. Create the minimal application package structure, dependency configuration using one consistent approach, settings/configuration module, structured logging setup, .env.example with placeholders only, and a basic FastAPI app with health endpoints if appropriate for this milestone.

Do not implement database models, RAG, LangGraph nodes, leave logic, UI, or deployment. Do not add unnecessary packages. Keep the app importable and the setup reproducible.

Add focused tests for configuration and health endpoints. Run the relevant tests and report actual command output/results. Stop after this milestone.
```

## 6. Prompt 2 — PostgreSQL models, migrations and seed data

```text
Implement only the PostgreSQL persistence milestone from ARCHITECTURE.md.

Read ARCHITECTURE.md and inspect the current project first. Before editing, list the model and migration changes you plan to make.

Implement SQLAlchemy 2.x models and repositories for employees, employee_leave_balances, conversation_sessions, leave_requests, and leave_balance_reservations. Implement Alembic migrations for the application-owned hr schema. Add the required foreign keys, composite/unique constraints, nonnegative checks, status constraints, and indexes. Use TIMESTAMPTZ for event timestamps and UUIDs for internal identifiers where specified.

Implement idempotent employee/balance seeding from task_data/employees.json. A rerun must not overwrite balances already changed by application transactions. Do not manually create or modify LangGraph's internal checkpoint tables; those are managed by the supported checkpointer setup later.

Do not implement graph nodes, RAG, API chat endpoints, or leave submission workflow yet. Add PostgreSQL integration tests using an isolated test database or clearly report if PostgreSQL is unavailable. Never silently substitute SQLite for the approved PostgreSQL design.

Run migrations and tests only against the configured development/test database after showing the target database configuration. Do not run destructive reset/drop commands without explicit approval. Report results and stop.
```

## 7. Prompt 3 — RAG ingestion and retrieval

```text
Implement only the RAG milestone from ARCHITECTURE.md.

Read the architecture and inspect all five task_data/policies Markdown files before coding. Keep employees.json out of the RAG corpus.

Build an ingestion pipeline that preserves Markdown section metadata, keeps FAQ question-answer pairs together, preserves table headers with table rows, and uses recursive splitting only for oversized sections. Start with the approved 300–400 token target, 450 token soft maximum, and approximately 40 token overlap only when splitting long sections. Attach accurate source filename/section metadata; do not invent document IDs, versions, dates, or owners when absent.

Use BAAI/bge-small-en-v1.5 as the local CPU embedding baseline, persistent Chroma storage, BM25 lexical retrieval, and RRF result fusion. Keep Qwen3-Embedding-0.6B as an optional benchmark, not a required runtime dependency. Ensure query and document embedding model/dimensions match. Add an ingestion hash/check so unchanged source files are not needlessly reprocessed.

Implement grounded answer generation and citation validation. Unsupported facts must be reported as unavailable in the supplied knowledge base. The model must not invent source labels or citations. Add tests for table/FAQ handling, hybrid retrieval, citation validation, relevant questions and unsupported questions.

Do not implement LangGraph integration or leave operations yet. Run tests and a small retrieval evaluation; report model download/resource requirements and results. Stop.
```

## 8. Prompt 4 — LangGraph state, classifier and read-intent routing

```text
Implement only the LangGraph foundation and read-only multi-intent milestone from ARCHITECTURE.md.

Create the typed graph state, separate trusted runtime context, reducers for messages/parallel intent results/errors, per-turn state reset, Pydantic intent schemas, and rule-assisted LLM intent classification. The classifier must produce a list of intents with stable IDs and sequence numbers. Confirmation/control actions must be interpreted against real pending graph state; a bare “yes” must not confirm unless confirmation is pending.

Implement the graph's read-only routing for policy questions, balance checks, leave-status checks, and unsupported actions. Use LangGraph Send for independent read-only tasks where appropriate. Merge results by intent ID and preserve the user's original intent order. Keep service implementations behind interfaces or use test doubles where the actual services are not ready.

Do not implement the leave write/confirmation workflow or FastAPI chat endpoint yet. Add graph tests for single intents, multiple intents, partial node failures, reducer behavior, per-turn reset, and invalid classifier output. Do not give the LLM direct database write access. Run the focused tests and stop.
```

## 9. Prompt 5 — Leave draft, validation, confirmation and atomic submission

```text
Implement only the leave application workflow milestone from ARCHITECTURE.md.

Support one active unsubmitted leave draft per conversation. Collect and preserve missing fields across turns. Only annual, sick, and casual leave are initially transactional because those are the balance-backed types in the supplied data.

Implement deterministic validation for the task's mandatory rules: positive whole-number days, sufficient available balance, valid non-past start date, the agreed sick-leave threshold/status rule, and duplicate employee + leave type + start date. Before implementing the sick-leave day-count interpretation, check the open decision in ARCHITECTURE.md. Do not silently choose calendar days versus working days or invent holiday behavior; report the ambiguity if it remains unresolved.

Implement a versioned draft. Any modification increments draft_version and clears previous validation/confirmation. Use LangGraph interrupt() for the explicit confirmation gate. No database side effect may occur before the interrupt. On resume, revalidate the exact confirmed version.

Implement the submission service as one PostgreSQL transaction: verify draft/version, lock the employee balance row with SELECT FOR UPDATE, enforce idempotency and duplicate checks, insert leave request, insert reservation, update available/reserved balances, commit. Roll back everything on failure. Retries of the same confirmed draft must return the existing committed result without creating another request/reservation. Do not hold a database transaction or row lock while waiting for the user or the LLM.

Cancellation before confirmation creates no leave record or reservation. Do not implement a full HR approval portal or post-submission rejection workflow.

Add tests for missing fields, invalid values, insufficient balance, duplicate requests, sick status, modify-invalidates-confirmation, confirm, cancel, replay/idempotency, and concurrent balance reservation. Stop after tests and report evidence.
```

## 10. Prompt 6 — FastAPI sessions and chat endpoint

```text
Implement only the FastAPI integration milestone from ARCHITECTURE.md.

Add POST /api/v1/sessions, POST /api/v1/sessions/{session_id}/messages, GET /health, and GET /health/ready. Keep routes thin and call the ConversationService/GraphService. Create a session-to-employee-to-thread mapping in PostgreSQL. For this assignment, employee ID selection is a development-only demo mechanism; do not describe it as production authentication.

The chat endpoint must resolve employee_id and thread_id from the saved session mapping, not from user-supplied chat payload fields. It must distinguish a new graph input from resuming a pending interrupt and return a safe typed response with status, assistant message, intent results, citations, and optional pending-action summary. Never expose raw graph state, database details, tracebacks, or another employee's data.

Use dependency injection and appropriately scoped async SQLAlchemy sessions. Do not share one AsyncSession concurrently across parallel graph tasks. Serialize or reject concurrent operations against the same thread_id using a shared coordination mechanism, not only an in-process lock.

Add API tests for session creation, unknown/inactive sessions, normal chat, interrupt/resume, error mapping, and cross-employee isolation. Stop after this milestone.
```

## 11. Prompt 7 — Acceptance, recovery, concurrency and failure tests

```text
Implement only the reliability and verification milestone from ARCHITECTURE.md.

Review the implementation against every acceptance scenario and every Definition of Done item. Add or complete end-to-end tests for all six supplied task scenarios, restart recovery for a pending confirmation and submitted leave request, idempotent submission after a simulated post-commit interruption, duplicate attempts from separate sessions, concurrent balance reservation, same-thread request serialization, cross-employee access isolation, LLM failure/invalid output, missing RAG evidence/citation mismatch, and partial failure of parallel read intents.

Use an isolated PostgreSQL test database and disposable Chroma path. Do not use production data or drop/reset an unverified database. Do not change application behavior merely to make tests pass without explaining the rule change.

Run the full automated test suite. Report exact commands, passed/failed/skipped counts, and any tests not run. Fix failures within this milestone only. Stop and provide a readiness report.
```

## 12. Prompt 8 — Minimal UI and project handoff

```text
Implement only the final project handoff milestone from ARCHITECTURE.md.

Create the simplest usable chat UI (Streamlit is acceptable) that creates/selects a demo employee session, sends messages to the FastAPI chat endpoint, displays assistant responses and citations, and supports continuing a pending confirmation conversation. Do not put business logic in the UI.

Complete README setup/run instructions, environment variables, PostgreSQL setup/migrations/seed steps, policy ingestion command, API startup, UI startup, test commands, architecture summary, and known limitations. Audit .env.example for placeholders only and confirm secrets, local database files, generated vector stores, caches and virtual environments are appropriately gitignored.

Run a clean-environment or documented smoke test where possible. Do not commit, push, deploy, or publish without explicit approval. Report exact commands/results and stop.
```

## 13. Review/remediation prompt (use after any milestone)

```text
Review only the changes from the immediately preceding milestone against ARCHITECTURE.md and the tests.

Do not add new features. Inspect the diff for scope creep, untrusted employee/session inputs, unsafe LLM-controlled actions, incorrect async database session sharing, missing transactions/constraints, non-idempotent side effects, checkpoint misuse, fabricated citations, secrets, and missing tests.

Run the focused tests and `git diff --check` (plus configured lint/type checks). Fix only defects in this milestone. Report findings, fixes, exact commands, test results, and residual risks. Do not start the next milestone.
```

## 14. Phase-completion handoff prompt

```text
Close out the current milestone without starting the next one.

Update the implementation status in the project documentation: completed work, key files, design decisions, commands/tests executed and their observed results, known limitations, unresolved decisions, and the recommended next milestone. Do not claim unrun tests passed. Do not commit, push, deploy, or perform external writes. Stop and wait for review.
```

---

## Recommended working habit

For each milestone, use **Plan first → Review plan → Implement → Test → Review diff → Approve next milestone**. Give Codex one prompt per milestone, not one prompt per tiny coding action. Keep the architecture document as the source of truth, and ask Codex to stop at the end of every milestone so you can inspect and understand the changes before proceeding.
