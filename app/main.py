"""FastAPI application entry point."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.database.connection import Database
from app.api.routes.chat import router as chat_router
from app.api.routes.chat import stream_router as chat_stream_router
from app.api.routes.health import router as health_router
from app.api.routes.sessions import router as sessions_router
from app.observability import create_langfuse_client

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the API application without initializing external services."""

    app_settings = settings or get_settings()
    configure_logging(app_settings.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        yield
        graph_service = getattr(application.state, "graph_service", None)
        if graph_service is not None:
            await graph_service.close()
        database = getattr(application.state, "database", None)
        if database is not None:
            await database.dispose()
        langfuse = getattr(application.state, "langfuse", None)
        if langfuse is not None:
            langfuse.flush()

    application = FastAPI(
        title=app_settings.app_name,
        version="0.1.0",
        debug=app_settings.debug,
        lifespan=lifespan,
    )
    application.state.database = (
        Database(app_settings) if app_settings.database_url is not None else None
    )
    application.state.rag_service = None
    application.state.langfuse = create_langfuse_client(app_settings)

    application.include_router(health_router)
    application.include_router(sessions_router)
    application.include_router(chat_router)
    application.include_router(chat_stream_router)

    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": "Invalid request payload."})

    @application.exception_handler(HTTPException)
    async def http_error_handler(
        request: Request, exc: HTTPException
    ) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    @application.exception_handler(Exception)
    async def unexpected_error_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        # Log only the exception type; avoid leaking request data or secrets.
        logger.error("Unhandled application exception: %s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"detail": "An unexpected server error occurred."},
        )

    return application


app = create_app()
