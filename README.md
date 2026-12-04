<<<<<<< HEAD
# HR Policy & Leave Assistant

A conversational assistant for grounded HR policy answers, employee leave balances, and safely confirmed leave requests. The project follows the approved design in `ARCHITECTURE.md`; development proceeds one milestone at a time.

## Design choices

- PostgreSQL is the source of truth for business records, accessed through SQLAlchemy and managed with Alembic migrations.
- LangGraph coordinates conversation flow; deterministic Python services enforce leave rules and perform writes only after explicit confirmation.
- Policy answers use hybrid retrieval over the separate policy corpus, combining local embeddings, Chroma, and BM25 with citations. Employee records and balances are not ingested.
- FastAPI provides the backend API, while the Streamlit UI communicates through that API. The LLM provider is configurable and optional.

## Requirements

- Python `>=3.12,<3.13`
- [uv](https://docs.astral.sh/uv/)

Install uv on Windows with its official installer if it is not already available:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

## Setup

From the project root in PowerShell:

```powershell
uv venv --python 3.12
uv lock
uv sync --all-groups
uv export --format requirements.txt --all-groups --no-emit-project --output-file requirements.txt
Copy-Item .env.example .env
```

`.env` is for local configuration and is ignored by Git. Keep credentials out of committed files.
Langfuse is an optional dependency; install it only when enabling tracing:

```powershell
uv sync --all-groups --extra observability
```

For PostgreSQL milestones, configure `HR_DATABASE_URL` with a PostgreSQL async URL
(`postgresql+asyncpg://...`) and set `HR_TEST_DATABASE_URL` to a separate,
dedicated test database. Do not use SQLite as a fallback.

After creating the `hr_assistant` database and its application role, run the HR
schema migration and employee seed from the project root:

```powershell
uv run alembic upgrade head
uv run python -m scripts.seed_employees
```

The integration-test URL must target a separate database whose name ends in
`_test`; integration tests do not drop databases or reset schemas.

## Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

VS Code is configured to use `.venv\Scripts\python.exe` for this workspace.

## Run the API

```powershell
uv run uvicorn app.main:app --reload
```

The basic health check is available at <http://127.0.0.1:8000/health>. It does not require PostgreSQL or LLM credentials.

## Run tests

```powershell
uv run pytest
```

## Run the Streamlit UI

In a second terminal, with the FastAPI server running:

```powershell
uv run streamlit run ui/app.py
```

The UI reads `HR_API_BASE_URL` from the environment or uses
`http://127.0.0.1:8000` by default. Select a demo employee, create a session,
and send policy or leave messages. Confirmation, modification and cancellation
remain controlled by the FastAPI/LangGraph backend.

## Policy RAG

The RAG corpus is limited to the five Markdown policies under `task_data/policies/`;
employee records and leave balances are never ingested. After dependency sync, index
the policies with local CPU embeddings (the first run downloads BAAI/bge-small-en-v1.5):

```powershell
uv run python -m scripts.ingest_policies
uv run python -m scripts.evaluate_rag              # Compare Vector, BM25, and Hybrid RRF across top_k=3, 4, 5
uv run python -m scripts.evaluate_rag --rerank     # Compare Hybrid RRF baselines against pool-10 -> CrossEncoder top-3
uv run python -m scripts.evaluate_rag --rerank-pools  # Compare reranker candidate pools (10, 15, 20 -> top-3)
```

Chroma data and the ingestion manifest are generated under `data/rag/` and are ignored
by Git. OpenRouter is optional and configured through `OPENROUTER_API_KEY`,
`HR_LLM_PROVIDER`, `HR_LLM_MODEL`, and `HR_LLM_BASE_URL`. If no provider is
configured, policy retrieval remains available but generation returns a
controlled unavailable status.

### Optional Langfuse tracing

Tracing is disabled by default. To enable it, set `HR_LANGFUSE_ENABLED=true` and
provide `HR_LANGFUSE_PUBLIC_KEY`, `HR_LANGFUSE_SECRET_KEY`, and
`HR_LANGFUSE_BASE_URL` in the local `.env`. Traces include operation names and
limited metadata only; user messages, model prompts/answers, retrieved policy
text, employee identifiers, and leave details are not attached.

### DeepEval answer evaluation

The existing retrieval evaluator reports Precision@K and Recall@K. The separate
DeepEval runner also measures answer correctness, faithfulness, answer relevance,
citation accuracy, and unsupported-answer refusal accuracy using manually
verified references in `tests/evaluation/rag_questions.jsonl`. It generates
answers with the configured OpenRouter model and reuses that provider for the
DeepEval judge:

```powershell
uv run python -m scripts.evaluate_answers --limit 3  # Quick 3-question DeepEval + LLM-judge smoke run
uv run python -m scripts.evaluate_answers            # Full DeepEval + LLM-judge answer & citation evaluation
```

The full run requires `OPENROUTER_API_KEY`, `HR_LLM_PROVIDER=openrouter`, and
`HR_LLM_MODEL`; it evaluates all dataset entries and writes a summary to the
ignored `data/rag/deepeval_results.json`. Use `--dataset`, `--output`, and
`--limit` to select a dataset, report path, or smaller smoke run.

When Langfuse tracing is enabled, each evaluation case gets a trace tagged with
the evaluation run ID, dataset filename, case ID, and judge model. The answer
correctness, faithfulness, answer relevancy, citation accuracy, and refusal
accuracy scores are attached to the case trace. Questions, answers, and retrieved
policy text are not added as trace input or output.

## Current scope

M0–M8 are implemented. M9.1 provides the Streamlit UI; optional Langfuse tracing
and dataset-driven DeepEval answer evaluation are also available. The UI
creates/selects demo employee sessions and sends messages only through the
existing FastAPI endpoints.
=======
# CW_Interns_Tasks
>>>>>>> internship/Abhilash_HR_Leave_Assistant
