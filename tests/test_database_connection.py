"""Database URL validation without opening a database connection."""

import pytest
from pydantic import SecretStr

from app.core.config import Settings
from app.database.connection import get_async_database_url


def test_database_url_is_optional_until_database_operations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HR_DATABASE_URL", raising=False)
    with pytest.raises(RuntimeError, match="HR_DATABASE_URL is required"):
        get_async_database_url(Settings(_env_file=None))


def test_database_url_requires_async_postgresql_driver() -> None:
    settings = Settings(
        database_url=SecretStr("sqlite:///must-not-be-used.db"),
        _env_file=None,
    )

    with pytest.raises(ValueError, match=r"postgresql\+asyncpg"):
        get_async_database_url(settings)


def test_application_database_url_must_target_hr_assistant() -> None:
    settings = Settings(
        database_url=SecretStr("postgresql+asyncpg://demo:secret@localhost/hr_assistant_test"),
        _env_file=None,
    )

    with pytest.raises(ValueError, match="must target hr_assistant") as error:
        get_async_database_url(settings)
    assert "secret" not in str(error.value)


def test_async_postgresql_url_repr_hides_password() -> None:
    settings = Settings(
        database_url=SecretStr("postgresql+asyncpg://demo:do-not-print@localhost/hr_assistant"),
        _env_file=None,
    )

    url = get_async_database_url(settings)

    assert url.drivername == "postgresql+asyncpg"
    assert "do-not-print" not in repr(url)
