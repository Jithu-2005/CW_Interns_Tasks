"""PostgreSQL test database fixtures; there is deliberately no SQLite fallback."""

from collections.abc import AsyncIterator, Iterator

import pytest
import pytest_asyncio
from alembic import command
from alembic.config import Config
from sqlalchemy.engine import URL, make_url
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import Settings


def validate_test_database_url(raw_url: str) -> URL:
    """Validate and return the single database reserved for integration tests."""

    try:
        url = make_url(raw_url)
    except Exception:
        raise ValueError("HR_TEST_DATABASE_URL is not a valid SQLAlchemy URL") from None
    if url.drivername != "postgresql+asyncpg":
        raise ValueError("HR_TEST_DATABASE_URL must use postgresql+asyncpg")
    if url.database != "hr_assistant_test":
        raise ValueError("HR_TEST_DATABASE_URL must target hr_assistant_test")
    return url


@pytest.fixture(scope="session")
def test_database_url() -> Iterator[URL]:
    configured_url = Settings().test_database_url
    if configured_url is None or not configured_url.get_secret_value():
        pytest.skip("Set HR_TEST_DATABASE_URL to a dedicated PostgreSQL test database")

    raw_url = configured_url.get_secret_value()
    try:
        url = validate_test_database_url(raw_url)
    except ValueError as exc:
        pytest.fail(str(exc))

    config = Config("alembic.ini")
    config.attributes["database_url"] = raw_url
    command.upgrade(config, "head")
    return url


@pytest_asyncio.fixture
async def db_session(test_database_url: URL) -> AsyncIterator[AsyncSession]:
    engine = create_async_engine(test_database_url, pool_pre_ping=True)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    async with factory() as session:
        transaction = await session.begin()
        try:
            yield session
        finally:
            await transaction.rollback()
    await engine.dispose()
