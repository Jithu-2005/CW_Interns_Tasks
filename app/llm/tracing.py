"""Langfuse instrumentation for the provider-neutral LLM client."""

from __future__ import annotations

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
