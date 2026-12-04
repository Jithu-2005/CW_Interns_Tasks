"""Minimal OpenRouter HTTP adapter using the existing HTTPX dependency."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator

import httpx
from pydantic import BaseModel, SecretStr, ValidationError

from app.llm.client import InvalidLLMOutputError, LLMError, LLMResponse

_MAX_STRUCTURED_OUTPUT_TOKENS = 8192


class OpenRouterClient:
    def __init__(
        self,
        *,
        api_key: SecretStr,
        model: str,
        base_url: str = "https://openrouter.ai/api/v1",
        timeout_seconds: float = 30.0,
        max_retries: int = 1,
        client: httpx.Client | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("OpenRouter model is required")
        if timeout_seconds <= 0:
            raise ValueError("LLM timeout must be positive")
        if max_retries < 0:
            raise ValueError("LLM max_retries cannot be negative")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self.client = client or httpx.Client(
            timeout=httpx.Timeout(timeout_seconds),
        )

    def complete_text(
        self,
        *,
        system: str,
        prompt: str,
        max_tokens: int = 800,
    ) -> LLMResponse:
        data = self._complete(
            system=system,
            prompt=prompt,
            max_tokens=max_tokens,
            response_format=None,
        )
        content = _message_content(data)
        return LLMResponse(text=content)

    def stream_text(
        self,
        *,
        system: str,
        prompt: str,
        max_tokens: int = 800,
    ) -> Iterator[str]:
        payload: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
            "stream": True,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }
        try:
            with self.client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
            ) as response:
                if response.status_code >= 400:
                    raise LLMError(
                        f"OpenRouter streaming failed with status {response.status_code}"
                    )
                for raw_line in response.iter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    token = delta.get("content")
                    if isinstance(token, str) and token:
                        yield token
        except httpx.HTTPError as exc:
            raise LLMError("OpenRouter streaming request failed") from exc

    def complete_json(
        self,
        *,
        system: str,
        prompt: str,
        max_tokens: int = 1200,
    ) -> dict[str, object]:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            data = self._complete(
                system=system,
                prompt=prompt,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
            content = _message_content(data)
            try:
                parsed = _parse_json_object(content)
            except json.JSONDecodeError as exc:
                last_error = exc
                if attempt < self.max_retries:
                    continue
                raise InvalidLLMOutputError("OpenRouter returned malformed JSON") from exc
            except InvalidLLMOutputError as exc:
                last_error = exc
                if attempt < self.max_retries:
                    continue
                raise
            if not isinstance(parsed, dict):
                raise InvalidLLMOutputError("OpenRouter JSON output must be an object")
            return parsed
        raise InvalidLLMOutputError("OpenRouter JSON output remained invalid") from last_error

    def complete_json_schema(
        self,
        *,
        system: str,
        prompt: str,
        schema: type[BaseModel],
        max_tokens: int = 4096,
    ) -> BaseModel:
        if max_tokens <= 0:
            raise ValueError("Structured output token limit must be positive.")
        if not isinstance(schema, type) or not issubclass(schema, BaseModel):
            raise TypeError("Structured output schema must be a Pydantic model.")

        schema_payload = _strict_json_schema(schema.model_json_schema())
        response_format: dict[str, object] = {
            "type": "json_schema",
            "json_schema": {
                "name": schema.__name__.lower(),
                "strict": True,
                "schema": schema_payload,
            },
        }
        for attempt in range(self.max_retries + 1):
            token_limit = min(max_tokens * (2**attempt), _MAX_STRUCTURED_OUTPUT_TOKENS)
            data = self._complete(
                system=system,
                prompt=prompt,
                max_tokens=token_limit,
                response_format=response_format,
                provider={"require_parameters": True},
            )
            try:
                choice = _first_choice(data)
            except InvalidLLMOutputError:
                if attempt < self.max_retries:
                    continue
                raise InvalidLLMOutputError(
                    "OpenRouter returned an invalid structured response."
                ) from None
            finish_reason = choice.get("finish_reason")
            if finish_reason == "length":
                continue
            if finish_reason != "stop":
                raise InvalidLLMOutputError(
                    "OpenRouter structured response did not finish normally."
                )

            try:
                content = _message_content(data)
                parsed = json.loads(content)
                if not isinstance(parsed, dict):
                    raise InvalidLLMOutputError(
                        "OpenRouter structured output must be a JSON object."
                    )
                return schema.model_validate(parsed)
            except (json.JSONDecodeError, InvalidLLMOutputError, ValidationError):
                if attempt < self.max_retries:
                    continue
                raise InvalidLLMOutputError(
                    "OpenRouter returned invalid structured output."
                ) from None

        raise InvalidLLMOutputError(
            "OpenRouter structured response remained truncated after retries."
        ) from None

    def _complete(
        self,
        *,
        system: str,
        prompt: str,
        max_tokens: int,
        response_format: dict[str, object] | None,
        provider: dict[str, object] | None = None,
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": 0,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        if provider is not None:
            payload["provider"] = provider

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.post(
                    f"{self.base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key.get_secret_value()}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()
                if not isinstance(data, dict):
                    raise InvalidLLMOutputError("OpenRouter returned a non-object response")
                return data
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_error = exc
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                raise LLMError(f"OpenRouter request failed with status {status}") from exc
            except (json.JSONDecodeError, InvalidLLMOutputError) as exc:
                if attempt < self.max_retries:
                    continue
                last_error = exc
        raise LLMError("OpenRouter request failed after retries") from last_error


def _first_choice(data: dict[str, object]) -> dict[str, object]:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise InvalidLLMOutputError("OpenRouter response contains no choices")
    first = choices[0]
    if not isinstance(first, dict):
        raise InvalidLLMOutputError("OpenRouter choice is invalid")
    return first


def _message_content(data: dict[str, object]) -> str:
    first = _first_choice(data)
    message = first.get("message")
    if not isinstance(message, dict):
        raise InvalidLLMOutputError("OpenRouter message is invalid")
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise InvalidLLMOutputError("OpenRouter message content is empty")
    return content.strip()


def _strict_json_schema(schema: dict[str, object]) -> dict[str, object]:
    def normalize(value: object) -> None:
        if isinstance(value, dict):
            value.pop("default", None)
            properties = value.get("properties")
            if isinstance(properties, dict):
                value["required"] = list(properties)
                value["additionalProperties"] = False
            for child in value.values():
                normalize(child)
        elif isinstance(value, list):
            for child in value:
                normalize(child)

    normalize(schema)
    return schema


def _parse_json_object(content: str) -> dict[str, object]:
    text = content.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise
        parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise InvalidLLMOutputError("OpenRouter JSON output must be an object")
    if "message" in parsed and "intents" not in parsed:
        raise InvalidLLMOutputError("OpenRouter echoed the prompt instead of structured output")
    return parsed
