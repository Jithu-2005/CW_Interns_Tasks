"""OpenRouter and structured LLM adapter tests."""

import httpx
import pytest
from pydantic import SecretStr

from app.graph.classifier import OpenRouterIntentClassifier
from app.graph.schemas import IntentType
from app.llm.openrouter import OpenRouterClient
from app.llm.client import InvalidLLMOutputError


def test_openrouter_classifier_validates_intent_output():
    class FakeClient:
        def complete_json(self, **kwargs):
            return {
                "intents": [
                    {
                        "intent_id": "intent-1",
                        "sequence": 1,
                        "intent_type": "CHECK_LEAVE_BALANCE",
                        "text": "leave balance",
                    }
                ]
            }

    result = OpenRouterIntentClassifier(FakeClient()).classify("How much leave do I have?")
    assert result.intents[0].intent_type == IntentType.CHECK_LEAVE_BALANCE


def test_openrouter_classifier_rejects_invalid_sequences():
    class FakeClient:
        def complete_json(self, **kwargs):
            return {
                "intents": [
                    {
                        "intent_id": "intent-1",
                        "sequence": 2,
                        "intent_type": "UNSUPPORTED_ACTION",
                        "text": "unsupported",
                    },
                    {
                        "intent_id": "intent-2",
                        "sequence": 2,
                        "intent_type": "POLICY_QUESTION",
                        "text": "policy",
                    },
                ]
            }

    from app.llm.client import InvalidLLMOutputError

    with pytest.raises(InvalidLLMOutputError):
        OpenRouterIntentClassifier(FakeClient()).classify("bad output")


def test_leave_slot_extraction_never_accepts_employee_id():
    class FakeClient:
        def complete_json(self, **kwargs):
            return {
                "leave_type": "sick",
                "start_date": "2027-01-04",
                "days": 3,
                "employee_id": "E999",
            }

    from app.llm.client import InvalidLLMOutputError

    with pytest.raises(InvalidLLMOutputError):
        OpenRouterIntentClassifier(FakeClient()).extract_leave_slots(
            "Apply 3 sick leave days for E999"
        )


def test_openrouter_json_output_requires_object():
    def handler(request: httpx.Request) -> httpx.Response:
        assert "/chat/completions" in str(request.url)
        assert request.headers["authorization"].startswith("Bearer ")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "[]"}}]},
        )

    transport = httpx.MockTransport(handler)
    client = OpenRouterClient(
        api_key=SecretStr("test-secret"),
        model="z-ai/glm-5.3-flash",
        max_retries=0,
        client=httpx.Client(transport=transport),
    )

    from app.llm.client import InvalidLLMOutputError

    with pytest.raises(InvalidLLMOutputError):
        client.complete_json(system="test", prompt="test")


def test_openrouter_http_status_is_sanitized():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "invalid"})

    transport = httpx.MockTransport(handler)
    client = OpenRouterClient(
        api_key=SecretStr("test-secret"),
        model="z-ai/glm-5.3-flash",
        max_retries=0,
        client=httpx.Client(transport=transport),
    )

    from app.llm.client import LLMError

    with pytest.raises(LLMError) as exc:
        client.complete_text(system="test", prompt="test")
    assert "401" in str(exc.value)


def test_openrouter_complete_json_extracts_fenced_object():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "```json\n{\"intents\":[]}\n```"}}]},
        )

    client = OpenRouterClient(
        api_key=SecretStr("test-secret"),
        model="z-ai/glm-5.3-flash",
        max_retries=0,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert client.complete_json(system="test", prompt="test") == {"intents": []}


def test_openrouter_complete_json_rejects_prompt_echo():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "{\"message\":\"What is sick leave?\"}"}}]},
        )

    client = OpenRouterClient(
        api_key=SecretStr("test-secret"),
        model="z-ai/glm-5.3-flash",
        max_retries=0,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(InvalidLLMOutputError):
        client.complete_json(system="test", prompt="test")
