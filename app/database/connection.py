"""Async PostgreSQL engine and SQLAlchemy session lifecycle helpers."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.engine import URL, make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import Settings, get_settings


def get_async_database_url(settings: Settings | None = None) -> URL:
    """Return a validated async PostgreSQL URL without exposing its credentials."""

    app_settings = settings or get_settings()
    configured_url = app_settings.database_url
    if configured_url is None or not configured_url.get_secret_value():
        raise RuntimeError("HR_DATABASE_URL is required for PostgreSQL operations")

    return validate_async_postgres_url(
        configured_url.get_secret_value(), expected_database="hr_assistant"
    )


def validate_async_postgres_url(raw_url: str, *, expected_database: str) -> URL:
    """Validate a PostgreSQL async URL against its explicitly allowed database."""

    try:
        url = make_url(raw_url)
    except Exception:
        raise ValueError("Database URL is not a valid SQLAlchemy URL") from None

    if url.drivername != "postgresql+asyncpg":
        raise ValueError("Database URL must use the postgresql+asyncpg driver")
    if url.database != expected_database:
        raise ValueError(f"Database URL must target {expected_database}")
    return url


class Database:
    """Own an async engine and its session factory for the application lifecycle."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.engine: AsyncEngine = create_async_engine(
            get_async_database_url(settings),
            pool_pre_ping=True,
        )
        self.session_factory = async_sessionmaker(
            bind=self.engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        """Yield a short-lived session; transaction ownership stays with callers."""

        async with self.session_factory() as session:
            yield session

    async def dispose(self) -> None:
        """Close pooled database connections."""

        await self.engine.dispose()
