import builtins
from contextlib import contextmanager

import pytest
from pydantic import SecretStr

from app.core.config import Settings
from app.llm.tracing import TracingLLMClient
from app.observability import create_langfuse_client


def test_langfuse_is_disabled_by_default() -> None:
    assert create_langfuse_client(Settings(_env_file=None)) is None


def test_enabled_langfuse_requires_both_keys() -> None:
    settings = Settings(langfuse_enabled=True, _env_file=None)

    with pytest.raises(ValueError, match="public and secret keys"):
        create_langfuse_client(settings)


def test_enabled_tracing_without_optional_package_fails_explicitly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        langfuse_enabled=True,
        langfuse_public_key=SecretStr("public-test"),
        langfuse_secret_key=SecretStr("secret-test"),
    )
    original_import = builtins.__import__

    def import_without_langfuse(name, *args, **kwargs):
        if name == "langfuse":
            raise ImportError("optional package is absent")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_langfuse)

    with pytest.raises(RuntimeError, match="optional package is not installed"):
        create_langfuse_client(settings)


def test_llm_trace_does_not_record_prompt_or_response() -> None:
    class FakeLangfuse:
        def __init__(self) -> None:
            self.observation: dict[str, object] | None = None

        @contextmanager
        def start_as_current_observation(self, **kwargs):
            self.observation = kwargs
            yield

    class FakeLLM:
        model = "test-model"

        def complete_text(self, **kwargs):
            assert kwargs["system"] == "PRIVATE SYSTEM"
            assert kwargs["prompt"] == "PRIVATE PROMPT"
            assert kwargs["max_tokens"] == 800
            return type("Response", (), {"text": "PRIVATE RESPONSE"})()

    langfuse = FakeLangfuse()
    llm = TracingLLMClient(FakeLLM(), langfuse)
    response = llm.complete_text(
        system="PRIVATE SYSTEM",
        prompt="PRIVATE PROMPT",
    )

    assert response.text == "PRIVATE RESPONSE"
    assert langfuse.observation is not None
    assert langfuse.observation["name"] == "openrouter.complete_text"
    assert langfuse.observation["metadata"] == {"operation": "complete_text"}
    assert "input" not in langfuse.observation
    assert "output" not in langfuse.observation
    assert "PRIVATE" not in repr(langfuse.observation)


def test_settings_parse_opt_in_langfuse_credentials(monkeypatch) -> None:
    monkeypatch.setenv("HR_LANGFUSE_ENABLED", "true")
    monkeypatch.setenv("HR_LANGFUSE_PUBLIC_KEY", "public-test")
    monkeypatch.setenv("HR_LANGFUSE_SECRET_KEY", "secret-test")

    settings = Settings(_env_file=None)

    assert settings.langfuse_enabled is True
    assert settings.langfuse_public_key == SecretStr("public-test")
    assert settings.langfuse_secret_key == SecretStr("secret-test")
