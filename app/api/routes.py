"""HTTP routes. Each handler has its own try/except and structured log line (Task 1 review fix);
the global handler in main.py is only a last resort."""
from __future__ import annotations

import logging
import time
import uuid

from fastapi import APIRouter, HTTPException, Path, Query, Request
from fastapi.responses import JSONResponse

from app.api.schemas import ChatRequest, ChatResponse, HistoryOut, LeaveRequestOut, MessageOut, SessionListOut, SessionSummaryOut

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


@router.get("/sessions", response_model=SessionListOut)
def list_sessions(request: Request, limit: int = Query(30, ge=1, le=100)) -> SessionListOut:
    """List recent saved conversations, newest first, for resuming a previous session.

    Args:
        limit: Max sessions to return (1-100, default 30).

    Returns:
        SessionListOut containing summary metadata and message preview for each session.

    Raises:
        HTTPException(500): Database failure (logged).
    """
    try:
        rows = request.app.state.container.sessions.list_sessions(limit)
    except Exception:
        log.exception("GET /sessions failed")
        raise HTTPException(status_code=500, detail="Could not list previous conversations.") from None
    return SessionListOut(sessions=[SessionSummaryOut(**r) for r in rows])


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
