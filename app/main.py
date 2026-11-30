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
