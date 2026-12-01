"""Policy chat API route."""

from uuid import UUID

from fastapi import APIRouter, HTTPException, Request, status

from app.api.dependencies import get_rag_service
from app.api.schemas import ChatRequest, ChatResponse
from app.services.session_service import (
    SessionInactiveError,
    SessionNotFoundError,
    SessionService,
)
from app.services.graph_service import ConcurrentThreadError, GraphService

router = APIRouter(prefix="/api/v1/sessions", tags=["chat"])


@router.post("/{session_id}/messages", response_model=ChatResponse)
async def send_message(
    session_id: UUID,
    payload: ChatRequest,
    request: Request,
) -> ChatResponse:
    database = getattr(request.app.state, "database", None)
    if database is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="PostgreSQL is unavailable.",
        )
    try:
        async with database.session() as db:
            session = await SessionService(db).resolve(session_id)
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session was not found.",
        ) from exc
    except SessionInactiveError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Session is inactive.",
        ) from exc

    try:
        rag = await get_rag_service(request)
        graph_service = getattr(request.app.state, "graph_service", None)
        if graph_service is None:
            graph_service = GraphService(
                database=database,
                rag=rag,
                langfuse=getattr(request.app.state, "langfuse", None),
            )
            await graph_service.initialize()
            request.app.state.graph_service = graph_service
        else:
            graph_service.rag = rag
        result = await graph_service.invoke(
            session_id=session_id,
            thread_id=session.thread_id,
            employee_id=session.employee_id,
            message=payload.message,
        )
    except Exception as exc:
        if isinstance(exc, ConcurrentThreadError):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Another operation is already active for this session.",
            ) from exc
        if isinstance(exc, (SessionNotFoundError, SessionInactiveError)):
            raise exc
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The policy retrieval service is unavailable.",
        ) from exc

    return ChatResponse(
        session_id=session_id,
        status=result["status"],
        assistant_message=result["assistant_message"],
        intent_results=result["intent_results"],
        citations=result["citations"],
        pending_action=result["pending_action"],
    )
