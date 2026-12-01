"""Provider-neutral LLM client protocol and result types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class LLMError(RuntimeError):
    pass


class InvalidLLMOutputError(LLMError):
    pass


@dataclass(frozen=True, slots=True)
class LLMResponse:
    text: str


class LLMClientProtocol(Protocol):
    def complete_text(
        self,
        *,
        system: str,
        prompt: str,
        max_tokens: int = 800,
    ) -> LLMResponse: ...

    def complete_json(
        self,
        *,
        system: str,
        prompt: str,
        max_tokens: int = 1200,
    ) -> dict[str, object]: ...
