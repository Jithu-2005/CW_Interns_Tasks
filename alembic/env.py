"""Async Alembic environment for application-owned HR tables."""

import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.ext.asyncio import async_engine_from_config

from app.core.config import Settings
from app.database.base import Base
from app.database import models  # noqa: F401 - register model metadata
from app.database.connection import validate_async_postgres_url

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def configured_url() -> str:
    """Resolve the database URL from an explicit command attribute or settings."""

    command_url = config.attributes.get("database_url")
    if command_url:
        return validate_async_postgres_url(
            str(command_url), expected_database="hr_assistant_test"
        ).render_as_string(hide_password=False)

    setting = Settings().database_url
    if setting is None or not setting.get_secret_value():
        raise RuntimeError("Set HR_DATABASE_URL before running Alembic")
    return validate_async_postgres_url(
        setting.get_secret_value(), expected_database="hr_assistant"
    ).render_as_string(hide_password=False)


def run_migrations_offline() -> None:
    url = configured_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        include_schemas=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        include_schemas=True,
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    section = config.get_section(config.config_ini_section) or {}
    section["sqlalchemy.url"] = configured_url()
    connectable = async_engine_from_config(
        section,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    try:
        async with connectable.connect() as connection:
            await connection.run_sync(do_run_migrations)
    finally:
        await connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_async_migrations())
