"""Session API routes."""

from fastapi import APIRouter, HTTPException, Request, status

from app.api.schemas import SessionCreateRequest, SessionCreateResponse
from app.services.session_service import (
    EmployeeNotFoundError,
    SessionService,
)

router = APIRouter(prefix="/api/v1/sessions", tags=["sessions"])


@router.post("", response_model=SessionCreateResponse)
async def create_session(
    payload: SessionCreateRequest,
    request: Request,
) -> SessionCreateResponse:
    database = getattr(request.app.state, "database", None)
    if database is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="PostgreSQL is unavailable.",
        )
    try:
        async with database.session() as db:
            record = await SessionService(db).create(payload.employee_id)
    except EmployeeNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Employee was not found or is inactive.",
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="PostgreSQL is unavailable.",
        ) from exc

    return SessionCreateResponse(
        session_id=record.session_id,
        employee_id=record.employee_id,
        thread_id=record.thread_id,
        is_active=record.is_active,
        created_at=record.created_at,
    )
