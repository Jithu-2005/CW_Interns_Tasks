"""OpenRouter and structured LLM adapter tests."""

import json

import httpx
import pytest
from pydantic import BaseModel, SecretStr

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
    request_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        request_payloads.append(json.loads(request.content))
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
    assert request_payloads[0]["response_format"] == {"type": "json_object"}
    assert "provider" not in request_payloads[0]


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


def test_openrouter_schema_output_sends_strict_schema_and_required_routing():
    class Item(BaseModel):
        label: str
        reason: str | None = None

    class Result(BaseModel):
        items: list[Item]

    requests: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"items":[{"label":"ok","reason":null}]}'},
                    }
                ]
            },
        )

    client = OpenRouterClient(
        api_key=SecretStr("test-secret"),
        model="z-ai/glm-5.3-flash",
        max_retries=0,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    result = client.complete_json_schema(
        system="test",
        prompt="test",
        schema=Result,
    )

    assert isinstance(result, Result)
    assert result.items[0].reason is None
    assert requests[0]["provider"] == {"require_parameters": True}
    response_format = requests[0]["response_format"]
    assert response_format["type"] == "json_schema"
    json_schema = response_format["json_schema"]
    assert json_schema["strict"] is True
    item_schema = json_schema["schema"]["$defs"]["Item"]
    assert item_schema["required"] == ["label", "reason"]
    assert item_schema["additionalProperties"] is False
    assert "default" not in item_schema["properties"]["reason"]


def test_openrouter_schema_output_retries_truncation_with_larger_budget():
    class Result(BaseModel):
        value: str

    token_limits: list[int] = []
    responses = [
        {"finish_reason": "length", "content": '{"value":'},
        {"finish_reason": "stop", "content": '{"value":"complete"}'},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        token_limits.append(payload["max_tokens"])
        completion = responses[len(token_limits) - 1]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": completion["finish_reason"],
                        "message": {"content": completion["content"]},
                    }
                ]
            },
        )

    client = OpenRouterClient(
        api_key=SecretStr("test-secret"),
        model="z-ai/glm-5.3-flash",
        max_retries=1,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    result = client.complete_json_schema(
        system="test",
        prompt="test",
        schema=Result,
        max_tokens=128,
    )

    assert result == Result(value="complete")
    assert token_limits == [128, 256]


def test_openrouter_schema_output_retries_malformed_response_shape():
    class Result(BaseModel):
        value: str

    responses = [
        {"unexpected": "shape"},
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": '{"value":"complete"}'},
                }
            ]
        },
    ]

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=responses.pop(0))

    client = OpenRouterClient(
        api_key=SecretStr("test-secret"),
        model="z-ai/glm-5.3-flash",
        max_retries=1,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    result = client.complete_json_schema(
        system="test",
        prompt="test",
        schema=Result,
    )

    assert result == Result(value="complete")


def test_openrouter_schema_output_retries_malformed_json_without_leaking_content():
    class Result(BaseModel):
        value: str

    requests = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"value":"PRIVATE OUTPUT'},
                    }
                ]
            },
        )

    client = OpenRouterClient(
        api_key=SecretStr("test-secret"),
        model="z-ai/glm-5.3-flash",
        max_retries=1,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(InvalidLLMOutputError) as error:
        client.complete_json_schema(
            system="test",
            prompt="test",
            schema=Result,
        )

    assert requests == 2
    assert "PRIVATE OUTPUT" not in str(error.value)


def test_openrouter_schema_output_fails_safely_after_invalid_shape():
    class Result(BaseModel):
        value: str

    requests = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": '{"private_data":"synthetic-sensitive-value"}'
                        },
                    }
                ]
            },
        )

    client = OpenRouterClient(
        api_key=SecretStr("test-secret"),
        model="z-ai/glm-5.3-flash",
        max_retries=1,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(InvalidLLMOutputError) as error:
        client.complete_json_schema(
            system="test",
            prompt="test",
            schema=Result,
        )

    assert requests == 2
    assert "synthetic-sensitive-value" not in str(error.value)
