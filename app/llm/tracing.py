"""Langfuse instrumentation for the provider-neutral LLM client."""

from __future__ import annotations

from collections.abc import Iterator

from pydantic import BaseModel

from app.llm.client import LLMResponse
from app.observability import LangfuseClient, observation


class TracingLLMClient:
    def __init__(self, client, langfuse: LangfuseClient) -> None:
        self.client = client
        self.langfuse = langfuse
        self.model = getattr(client, "model", None)

    def complete_text(
        self,
        *,
        system: str,
        prompt: str,
        max_tokens: int = 800,
    ) -> LLMResponse:
        with observation(
            self.langfuse,
            name="openrouter.complete_text",
            as_type="generation",
            metadata={"operation": "complete_text"},
            model=self.model,
        ):
            return self.client.complete_text(
                system=system,
                prompt=prompt,
                max_tokens=max_tokens,
            )

    def stream_text(
        self,
        *,
        system: str,
        prompt: str,
        max_tokens: int = 800,
    ) -> Iterator[str]:
        with observation(
            self.langfuse,
            name="openrouter.stream_text",
            as_type="generation",
            metadata={"operation": "stream_text"},
            model=self.model,
        ):
            yield from self.client.stream_text(
                system=system,
                prompt=prompt,
                max_tokens=max_tokens,
            )

    def complete_json(
        self,
        *,
        system: str,
        prompt: str,
        max_tokens: int = 1200,
    ) -> dict[str, object]:
        with observation(
            self.langfuse,
            name="openrouter.complete_json",
            as_type="generation",
            metadata={"operation": "complete_json"},
            model=self.model,
        ):
            return self.client.complete_json(
                system=system,
                prompt=prompt,
                max_tokens=max_tokens,
            )

    def complete_json_schema(
        self,
        *,
        system: str,
        prompt: str,
        schema: type[BaseModel],
        max_tokens: int = 4096,
    ) -> BaseModel:
        with observation(
            self.langfuse,
            name="openrouter.complete_json_schema",
            as_type="generation",
            metadata={"operation": "complete_json_schema"},
            model=self.model,
        ):
            return self.client.complete_json_schema(
                system=system,
                prompt=prompt,
                schema=schema,
                max_tokens=max_tokens,
            )
