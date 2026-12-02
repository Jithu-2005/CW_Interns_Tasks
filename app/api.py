'''FastAPI application factory (see app/main.py for the ASGI entrypoint).'''

from __future__ import annotations
import logging
import re
import uuid
from fastapi import (FastAPI, HTTPException, Request)
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import text
from app.agent.orchestrator import Assistant
from app.bootstrap import build_assistant
from app.config import Settings, get_settings
from app.logging_config import setup_logging
from app.observability import flush_langfuse
log = logging.getLogger(__name__)
SESSION_ID_RE = re.compile('^[A-Za-z0-9_-]{1,64}$')

class ChatRequest(BaseModel):
    session_id: 'str | None' = Field(default=None, description='Omit to start a new session')
    message: 'str' = Field(min_length=1, max_length=2000)

class ChatResponse(BaseModel):
    session_id: 'str'
    thread_id: 'str'
    reply: 'str'
    intents: 'list[str]'
    stage: 'str'
    employee_id: 'str | None'
    draft: 'dict'
    request_id: 'str | None' = None

def create_app(assistant: Assistant | None=None, settings: Settings | None=None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings.log_level, settings.log_file)
    app = FastAPI(title='HR Policy & Leave Assistant', version='1.0.0')
    app.state.assistant = assistant or build_assistant(settings)
    @app.on_event('shutdown')
    def shutdown() -> None:
        flush_langfuse()
        store = getattr(app.state.assistant, 'store', None)
        db = getattr(store, 'db', None)
        if db is not None:
            db.close()

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
        log.exception('unhandled API error: %s', exc)
        return JSONResponse(status_code=500, content={'detail': 'Internal error. Please try again.'})

    @app.get('/health')
    def health() -> dict:
        try:
            with app.state.assistant.store.db.engine.connect() as conn:
                conn.execute(text('SELECT 1'))
        except Exception:
            raise HTTPException(status_code=503, detail='Database unavailable')
        return {'status': 'ok', 'database': 'connected'}

    @app.post('/sessions')
    def create_session() -> dict:
        sid = uuid.uuid4().hex
        identity = app.state.assistant.store.ensure_session(sid)
        return identity

    @app.get('/sessions')
    def list_sessions() -> dict:
        return {'sessions': app.state.assistant.store.sessions(limit=100)}

    @app.post('/chat', response_model=ChatResponse)
    def chat(req: ChatRequest) -> ChatResponse:
        sid = req.session_id or uuid.uuid4().hex
        if not SESSION_ID_RE.match(sid):
            raise HTTPException(status_code=422, detail='session_id must match [A-Za-z0-9_-]{1,64}')
        if not req.message.strip():
            raise HTTPException(status_code=422, detail='message must not be blank')
        app.state.assistant.store.ensure_session(sid)
        result = app.state.assistant.handle_message(sid, req.message)
        thread_id = app.state.assistant.store.thread_id(sid)
        return ChatResponse(session_id=sid, thread_id=thread_id, reply=result.reply, intents=result.intents, stage=result.stage, employee_id=result.employee_id, draft=result.draft, request_id=result.request_id)

    @app.get('/sessions/{session_id}/history')
    def history(session_id: str) -> dict:
        if not SESSION_ID_RE.match(session_id):
            raise HTTPException(status_code=422, detail='invalid session_id')
        thread_id = app.state.assistant.store.thread_id(session_id)
        if thread_id is None:
            raise HTTPException(status_code=404, detail='Session not found')
        state = app.state.assistant.get_state(session_id)
        return {'session_id': session_id, 'thread_id': thread_id, 'stage': state.stage, 'employee_id': state.employee_id, 'messages': app.state.assistant.store.all_history(session_id)}

    @app.get('/sessions/{session_id}/summary')
    def session_summary(session_id: str) -> dict:
        if not SESSION_ID_RE.match(session_id):
            raise HTTPException(status_code=422, detail='invalid session_id')
        if app.state.assistant.store.thread_id(session_id) is None:
            raise HTTPException(status_code=404, detail='Session not found')
        return {'session_id': session_id, 'summary': app.state.assistant.store.get_summary(session_id)}

    @app.get('/leave-requests/{request_id}')
    def leave_request(request_id: str) -> dict:
        rec = app.state.assistant.leave.get_request(request_id)
        if not rec:
            raise HTTPException(status_code=404, detail='Leave request not found')
        return rec.__dict__

    return app

