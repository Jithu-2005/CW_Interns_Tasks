"""Groq LLM access.

Groq exposes an OpenAI-compatible API, so we use the `openai` SDK pointed at Groq's base URL.
When Langfuse is enabled we import the *Langfuse drop-in* (`langfuse.openai.OpenAI`), which
automatically records every call as a "generation" (model, prompt, output, tokens, latency)
nested under whichever @observe span is active.

Everything above this file depends only on the tiny `LLMClient` protocol, which is what lets
the tests swap in a scripted fake without any network.
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Protocol

from app import observability
from app.config import Settings

log = logging.getLogger("llm.client")

_RETRIABLE = {"APIConnectionError", "APITimeoutError", "RateLimitError", "InternalServerError"}


class LLMError(Exception):
    """Any failure talking to / parsing the model. Callers degrade gracefully on it."""


class LLMClient(Protocol):
    """Minimal interface the agent needs from any LLM (Groq in prod, ScriptedLLM in tests)."""

    def complete_json(self, *, name: str, system: str, user: str, model: str) -> dict:
        """Return the model's reply parsed as a JSON object. Raise LLMError on any failure."""
        ...


class GroqLLM:
    """Groq chat-completions client with JSON mode, a request timeout and bounded retry."""

    def __init__(self, settings: Settings):
        """Keep settings; the SDK client is created on first use."""
        self._s = settings
        self._client = None

    @property
    def configured(self) -> bool:
        """True when an API key is set."""
        return bool(self._s.groq_api_key)

    def _get_client(self):
        """Create (once) and return the OpenAI-compatible Groq client."""
        if self._client is None:
            if not self._s.groq_api_key:
                raise LLMError("GROQ_API_KEY is not set")
            if observability.ENABLED:
                from langfuse.openai import OpenAI  
            else:
                from openai import OpenAI  
            self._client = OpenAI(
                api_key=self._s.groq_api_key,
                base_url=self._s.groq_base_url,
                timeout=self._s.llm_timeout_s,
                max_retries=0,  
            )
        return self._client

    def complete_json(self, *, name: str, system: str, user: str, model: str) -> dict:
        """Call Groq in JSON mode and return the parsed object.

        Retries (with backoff, at most `llm_max_retries` extra attempts) only on transient
        problems: connection or timeout errors, 429, 5xx, invalid JSON, and Groq's
        `json_validate_failed`. Other errors (e.g. 401 bad key) fail immediately.

        Args:
            name: Logical call name ("planner-llm" / "policy-answer-llm"), used for logs and Langfuse.
            system: System prompt.
            user: User prompt.
            model: Groq model id.

        Returns:
            The JSON object (dict) produced by the model.

        Raises:
            LLMError: Missing API key, or the call still fails after the allowed retries.
        """
        client = self._get_client()
        kwargs = dict(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        if observability.ENABLED:
            kwargs["name"] = name  

        last_exc: Exception | None = None
        for attempt in range(self._s.llm_max_retries + 1):
            try:
                resp = client.chat.completions.create(**kwargs)
                return _parse_json(resp.choices[0].message.content or "")
            except LLMError as exc:  
                last_exc = exc
            except Exception as exc:
                last_exc = exc
                cls = type(exc).__name__
                json_glitch = cls == "BadRequestError" and "json_validate_failed" in str(exc)
                if cls not in _RETRIABLE and not json_glitch:
                    break
            log.warning("LLM call %s failed (attempt %d): %s", name, attempt + 1, last_exc)
            if attempt < self._s.llm_max_retries:
                time.sleep(_retry_delay(last_exc, attempt))
        log.error("LLM call %s gave up: %s", name, last_exc)
        raise LLMError(f"{name}: {type(last_exc).__name__}") from last_exc


def _retry_delay(exc: Exception | None, attempt: int) -> float:
    """Return retry wait in seconds, honoring Groq rate-limit cooldown hints when present."""
    base = min(2**attempt * 0.5, 4.0)
    if exc is None or type(exc).__name__ != "RateLimitError":
        return base
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None)
    header = headers.get("retry-after") if headers else None
    if header:
        try:
            return min(max(float(header) + 0.3, base), 20.0)
        except ValueError:
            pass
    m = re.search(r"try again in\s+(\d+(?:\.\d+)?)s", str(exc), re.IGNORECASE)
    if m:
        return min(max(float(m.group(1)) + 0.3, base), 20.0)
    return base


def _parse_json(text: str) -> dict:
    """Parse model output into a dict, tolerating ```json fences. Raises LLMError if it is not a JSON object."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMError("model returned invalid JSON") from exc
    if not isinstance(data, dict):
        raise LLMError("model returned non-object JSON")
    return data
