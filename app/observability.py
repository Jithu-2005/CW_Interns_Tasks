"""Opt-in Langfuse tracing with content-minimized spans."""

from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager
from importlib import import_module
from typing import Any, Literal, Protocol

from app.core.config import Settings


class LangfuseClient(Protocol):
    def start_as_current_observation(
        self,
        *,
        name: str,
        as_type: Literal["span", "chain", "retriever", "generation"],
        metadata: dict[str, object] | None = None,
        model: str | None = None,
    ) -> AbstractContextManager[Any]: ...

    def score_current_trace(
        self,
        *,
        name: str,
        value: float | str,
        data_type: Literal["NUMERIC", "BOOLEAN"] | None = None,
    ) -> None: ...

    def flush(self) -> None: ...


def create_langfuse_client(settings: Settings) -> LangfuseClient | None:
    if not settings.langfuse_enabled:
        return None
    if settings.langfuse_public_key is None or settings.langfuse_secret_key is None:
        raise ValueError(
            "Langfuse tracing is enabled but its public and secret keys are not configured."
        )
    try:
        langfuse_module = import_module("langfuse")
    except ImportError as exc:
        raise RuntimeError(
            "Langfuse tracing is enabled but the optional package is not installed. "
            "Install the observability extra."
        ) from exc
    return langfuse_module.Langfuse(
        public_key=settings.langfuse_public_key.get_secret_value(),
        secret_key=settings.langfuse_secret_key.get_secret_value(),
        base_url=settings.langfuse_base_url,
        environment=settings.environment,
        tracing_enabled=True,
    )


@contextmanager
def observation(
    client: LangfuseClient | None,
    *,
    name: str,
    as_type: Literal["span", "chain", "retriever", "generation"] = "span",
    metadata: dict[str, object] | None = None,
    model: str | None = None,
) -> Generator[None, None, None]:
    if client is None:
        yield
        return
    with client.start_as_current_observation(
        name=name,
        as_type=as_type,
        metadata=metadata,
        model=model,
    ):
        yield
