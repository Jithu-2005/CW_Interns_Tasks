"""Ensure integration tests are unable to target the application database."""

import pytest

from tests.integration.conftest import validate_test_database_url


def test_integration_guard_accepts_the_dedicated_test_database() -> None:
    url = validate_test_database_url("postgresql+asyncpg://localhost/hr_assistant_test")
    assert url.database == "hr_assistant_test"


def test_integration_guard_rejects_the_application_database() -> None:
    with pytest.raises(ValueError, match="must target hr_assistant_test"):
        validate_test_database_url("postgresql+asyncpg://localhost/hr_assistant")


def test_integration_guard_rejects_non_postgresql_urls() -> None:
    with pytest.raises(ValueError, match=r"must use postgresql\+asyncpg"):
        validate_test_database_url("sqlite:///hr_assistant_test.db")
