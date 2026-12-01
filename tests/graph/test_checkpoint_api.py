"""Installed LangGraph checkpoint API compatibility checks."""

import inspect
import asyncio
import sys

import pytest
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from app.core.config import Settings

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def test_async_postgres_saver_has_supported_async_methods():
    assert callable(AsyncPostgresSaver.from_conn_string)
    assert callable(AsyncPostgresSaver.setup)
    assert callable(AsyncPostgresSaver.aput)
    assert callable(AsyncPostgresSaver.aget_tuple)


@pytest.mark.asyncio
async def test_async_postgres_saver_setup_on_test_database():
    configured = Settings().test_database_url
    if configured is None:
        pytest.skip("Set HR_TEST_DATABASE_URL to verify PostgreSQL checkpointing")
    raw_url = configured.get_secret_value()
    if raw_url.startswith("postgresql+asyncpg://"):
        raw_url = "postgresql://" + raw_url.split("://", 1)[1]
    context = AsyncPostgresSaver.from_conn_string(raw_url)
    saver = await context.__aenter__()
    try:
        await saver.setup()
        assert await saver.aget_tuple(
            {"configurable": {"thread_id": "checkpoint-verification-missing"}}
        ) is None
    finally:
        await context.__aexit__(None, None, None)
