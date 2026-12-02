# HR Policy & Leave Assistant

A conversational assistant that answers HR policy questions from a local knowledge base (RAG, with citations),
shows leave balances, submits leave requests with **deterministic validation + explicit confirmation**, and
reports request status. It handles single- and multi-intent messages across multi-turn sessions.

* **LLM:** Groq (free tier), default model `llama-3.3-70b-versatile`
* **Frontend:** Streamlit (separate process, talks to the API over HTTP)
* **Backend:** FastAPI + SQLite · **Retrieval:** local BM25 (no embeddings / no extra services)
* **Tests:** 114 automated tests, fully offline (scripted fake LLM)

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                    # then put your Groq key in .env
uvicorn app.main:app --reload                           # terminal 1: backend API (http://127.0.0.1:8000/docs)
streamlit run frontend/streamlit_app.py                 # terminal 2: chat UI (http://localhost:8501)
```

Get a free key at <https://console.groq.com/keys>. Without a key the app still starts; model-dependent
turns return a friendly "model unavailable" message (confirm/cancel still work).

## Run the tests

```bash
pip install -r requirements.txt   # includes pytest + httpx
pytest
```

Configuration lives in `.env` (see `.env.example`): API key, `LLM_TIMEOUT_SECONDS`, `LLM_MAX_RETRIES`, paths, logging.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/chat` | `{"session_id": "optional", "message": "..."}` -> reply, intents, stage, draft, request_id |
| GET | `/sessions/{id}/history` | stored conversation |
| GET | `/leave-requests/{request_id}` | a saved leave record |
| GET | `/health` | liveness |

## Design choices (short)

1. **LLM classifies, code decides.** The LLM is used for (a) splitting a message into intents and (b) phrasing policy
   answers from retrieved passages. Balances, validation, status, persistence and the confirmation state machine are plain code.
2. **Documented tools via `@tool`.** Every capability (`search_policy`, `get_leave_balance`, `get_leave_status`, `list_leave_requests`,
   `resolve_date`, `validate_leave_request`, `submit_leave_request`) is a docstring'd function decorated with `@tool` (`app/agent/tools.py`).
   The decorator captures the docstring + signature and logs every call; the orchestrator uses only this registry, and only one tool is a write tool.
3. **Writes only via explicit confirmation.** A record is created only when the user's whole message is a confirmation phrase
   ("confirm", "yes", ...). That match is deterministic (not LLM-driven). Confirmation stores a fingerprint of the exact
   request; any change invalidates it, everything is re-validated, and a fresh confirmation is required.
4. **RAG grounding.** Markdown is chunked by heading/FAQ item (each chunk keeps file + doc-ID + section). BM25 retrieves
   top-k; if nothing scores above a threshold the assistant refuses **without calling the LLM**. The LLM must answer only from
   the passages, return the passage IDs it used, and say "not available" otherwise; citations are validated against what was retrieved.
5. **Dates and IDs are never LLM-computed.** The LLM returns the user's raw date phrase ("next Monday"); `dates.py` resolves it
   against the server clock. Employee/request IDs are extracted by regex from the user's text.
6. **Balances = granted balance - already requested days** (SQLite is the source of truth), so users can't over-book.
   The repository re-checks balance and duplicates inside one `BEGIN IMMEDIATE` transaction and a `UNIQUE(employee, type, start_date)` index.
7. **Multi-intent order.** Policy/balance/status intents are executed first and immediately; unsupported parts get a polite note;
   the leave workflow (which may need more info or confirmation) is always last in the reply. Read intents that lack an employee ID are deferred and run once the ID is given.
8. **Isolation & persistence.** State is keyed by `session_id`, stored in SQLite (survives restarts), with a per-session lock.
9. **Failure handling.** Any LLM failure -> friendly message (RAG falls back to cited excerpts); any unexpected exception -> generic apology + logged traceback.

## Business rules enforced

`days` positive whole number · `days <=` available balance · `start_date` valid and not in the past ·
sick `> 2` days -> `PENDING_MEDICAL_DOC_REVIEW`, otherwise `SUBMITTED` · duplicate `(employee, type, start_date)` rejected ·
extra policy rule from `leave_policy.md` §4.3: casual leave max 3 consecutive days per request.

## Known limitations

* No authentication: the employee ID is taken from the conversation (mock data). Use SSO in production.
* Only annual/sick/casual are submittable (these are the balances in `employees.json`); cancelling a submitted request is out of scope.
* Weekday/holiday counting is not computed; the user states working days.
