"""Health and readiness routes."""

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

from app.api.dependencies import get_rag_service, check_database_ready
from app.database.connection import Database

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/health/ready")
async def ready(request: Request) -> JSONResponse:
    database: Database | None = getattr(request.app.state, "database", None)
    rag_ready = True
    try:
        rag_service = await get_rag_service(request)
        rag_ready = rag_service.store.collection.count() >= 0
    except Exception:
        rag_ready = False

    try:
        database_ready = await check_database_ready(database)
    except Exception:
        database_ready = False

    readiness_status = "ready" if database_ready and rag_ready else "not_ready"
    return JSONResponse(
        status_code=status.HTTP_200_OK if readiness_status == "ready" else status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "status": readiness_status,
            "database": "ready" if database_ready else "not_ready",
            "rag": "ready" if rag_ready else "not_ready",
        },
    )
