"""Focused tests for the Streamlit HTTP API client."""

import httpx

from ui.api_client import APIClient


def test_create_session_request_shape():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/api/v1/sessions"
        assert request.content == b'{"employee_id":"E101"}'
        return httpx.Response(
            200,
            json={
                "session_id": "11111111-1111-1111-1111-111111111111",
                "employee_id": "E101",
                "thread_id": "thread-test",
                "is_active": True,
                "created_at": "2026-01-01T00:00:00Z",
            },
        )

    client = APIClient(
        "http://test",
        transport=httpx.MockTransport(handler),
    )
    result = client.create_session("E101")
    client.close()
    assert result.ok
    assert result.data["employee_id"] == "E101"


def test_send_message_and_pending_action_response():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/sessions/11111111-1111-1111-1111-111111111111/messages"
        return httpx.Response(
            200,
            json={
                "session_id": "11111111-1111-1111-1111-111111111111",
                "status": "awaiting_user_input",
                "assistant_message": "Please confirm.",
                "intent_results": [],
                "citations": [],
                "pending_action": {
                    "type": "leave_confirmation",
                    "draft_id": "22222222-2222-2222-2222-222222222222",
                    "draft_version": 1,
                    "leave_type": "sick",
                    "start_date": "2027-01-04",
                    "days": 3,
                    "status": "PENDING_MEDICAL_DOC_REVIEW",
                    "allowed_actions": ["confirm", "modify", "cancel"],
                },
            },
        )

    client = APIClient(
        "http://test",
        transport=httpx.MockTransport(handler),
    )
    result = client.send_message(
        "11111111-1111-1111-1111-111111111111",
        "Apply for 3 days sick leave",
    )
    client.close()
    assert result.ok
    assert result.data["status"] == "awaiting_user_input"
    assert result.data["pending_action"]["allowed_actions"] == [
        "confirm",
        "modify",
        "cancel",
    ]


def test_api_client_maps_timeout_to_safe_result():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("timeout")

    client = APIClient(
        "http://test",
        transport=httpx.MockTransport(handler),
    )
    result = client.ready()
    client.close()
    assert not result.ok
    assert result.status_code == 504
    assert result.data["detail"] == "Backend request timed out."
