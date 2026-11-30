"""LLM client: JSON parsing plus the retry / give-up policy, tested against a fake SDK (no network)."""
import dataclasses
import unittest
from types import SimpleNamespace
from unittest import mock

from app.config import Settings
from app.llm.client import GroqLLM, LLMError, _parse_json, _retry_delay


# Exception classes are matched by NAME in client.py, so these stand in for the openai SDK's errors.
class RateLimitError(Exception):
    pass


class APITimeoutError(Exception):
    pass


class AuthenticationError(Exception):
    pass


class _FakeCompletions:
    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    def create(self, **kwargs):
        self.calls += 1
        item = self.outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=item))])


def _llm_with(outcomes, retries=2):
    llm = GroqLLM(dataclasses.replace(Settings(), groq_api_key="test-key", llm_max_retries=retries))
    fake = _FakeCompletions(outcomes)
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=fake))  # bypass the real SDK
    return llm, fake


@mock.patch("app.llm.client.time.sleep", lambda *_: None)  # no real backoff waits in tests
class RetryPolicyTests(unittest.TestCase):
    def call(self, llm):
        return llm.complete_json(name="t", system="s", user="u", model="m")

    def test_transient_errors_are_retried_then_succeed(self):
        llm, fake = _llm_with([RateLimitError("429"), APITimeoutError("slow"), '{"ok": true}'])
        self.assertEqual(self.call(llm), {"ok": True})
        self.assertEqual(fake.calls, 3)

    def test_invalid_json_is_retried(self):
        llm, fake = _llm_with(["not json", '{"ok": 1}'])
        self.assertEqual(self.call(llm), {"ok": 1})
        self.assertEqual(fake.calls, 2)

    def test_non_retriable_error_fails_immediately(self):
        llm, fake = _llm_with([AuthenticationError("401 bad key"), '{"never": "reached"}'])
        with self.assertRaises(LLMError):
            self.call(llm)
        self.assertEqual(fake.calls, 1)

    def test_gives_up_after_max_retries(self):
        llm, fake = _llm_with([RateLimitError("429")] * 5, retries=2)
        with self.assertRaises(LLMError):
            self.call(llm)
        self.assertEqual(fake.calls, 3)  # 1 attempt + 2 retries, then a clean LLMError


class LLMClientTests(unittest.TestCase):
    def test_parse_json_strips_code_fences(self):
        self.assertEqual(_parse_json('```json\n{"a": 1}\n```'), {"a": 1})

    def test_invalid_or_non_object_json_raises_llm_error(self):
        for bad in ("not json", "[1, 2]", ""):
            with self.assertRaises(LLMError):
                _parse_json(bad)

    def test_missing_api_key_is_a_clean_llm_error(self):
        llm = GroqLLM(dataclasses.replace(Settings(), groq_api_key=""))
        self.assertFalse(llm.configured)
        with self.assertRaises(LLMError):
            llm.complete_json(name="x", system="s", user="u", model="m")

    def test_retry_delay_honors_rate_limit_hints(self):
        self.assertAlmostEqual(_retry_delay(RateLimitError("Please try again in 3.27s."), 0), 3.57)
        err_with_header = RateLimitError("429")
        err_with_header.response = SimpleNamespace(headers={"retry-after": "25"})
        self.assertEqual(_retry_delay(err_with_header, 0), 20.0)
        self.assertEqual(_retry_delay(RateLimitError("429"), 0), 0.5)
        self.assertEqual(_retry_delay(APITimeoutError("Please try again in 9s."), 1), 1.0)
