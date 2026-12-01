"""Tests for environment-backed settings."""

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_settings_defaults_do_not_require_external_services(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "HR_APP_NAME",
        "HR_ENVIRONMENT",
        "HR_DEBUG",
        "HR_LOG_LEVEL",
        "HR_DATABASE_URL",
        "HR_TEST_DATABASE_URL",
        "HR_LLM_PROVIDER",
        "HR_LLM_MODEL",
        "HR_LLM_API_KEY",
        "OPENROUTER_API_KEY",
        "HR_LANGFUSE_ENABLED",
        "HR_LANGFUSE_PUBLIC_KEY",
        "HR_LANGFUSE_SECRET_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    settings = Settings(_env_file=None)

    assert settings.app_name == "HR Policy and Leave Assistant"
    assert settings.environment == "development"
    assert settings.debug is False
    assert settings.log_level == "INFO"
    assert settings.database_url is None
    assert settings.llm_model is None
    assert settings.llm_api_key is None
    assert settings.openrouter_api_key is None
    assert settings.langfuse_enabled is False
    assert settings.langfuse_public_key is None
    assert settings.langfuse_secret_key is None


def test_environment_variables_override_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HR_APP_NAME", "Test HR Assistant")
    monkeypatch.setenv("HR_DEBUG", "true")
    monkeypatch.setenv("HR_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("HR_LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("HR_LLM_MODEL", "z-ai/glm-5.3-flash")
    monkeypatch.setenv("HR_LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    settings = Settings(_env_file=None)

    assert settings.app_name == "Test HR Assistant"
    assert settings.debug is True
    assert settings.log_level == "DEBUG"
    assert settings.llm_provider == "openrouter"
    assert settings.llm_model == "z-ai/glm-5.3-flash"
    assert settings.llm_base_url == "https://openrouter.ai/api/v1"
    assert settings.openrouter_api_key is not None


def test_invalid_environment_fails_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HR_ENVIRONMENT", "staging")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)
