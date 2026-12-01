"""FastAPI API route tests."""

from datetime import datetime, timezone
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import UUID

from fastapi.testclient import TestClient

from app.api.dependencies import get_db_session, get_rag_service
from app.core.config import Settings
from app.database.models import ConversationSession, Employee
from app.main import create_app


class FakeSession:
    def __init__(self, employee: Employee | None = None, conversation: ConversationSession | None = None):
        self.employee = employee
        self.conversation = conversation
        self.pending = []

    async def get(self, model: type, key: object):
        if model is Employee:
            return self.employee
        if model is ConversationSession:
            return self.conversation
        return None

    def add(self, value: object) -> None:
        self.pending.append(value)

    async def commit(self) -> None:
        return None

    async def refresh(self, value: object) -> None:
        if isinstance(value, ConversationSession):
            value.created_at = datetime.now(timezone.utc)
            value.updated_at = datetime.now(timezone.utc)


class FakeRAG:
    def answer(self, message: str) -> dict[str, object]:
        return {
            "status": "generation_unavailable",
            "assistant_message": "Answer generation is unavailable.",
            "citations": [],
            "evidence_reason": "No LLM provider is configured.",
        }


class FakeGraph:
    async def invoke(self, **kwargs: object) -> dict[str, object]:
        return {
            "status": "generation_unavailable",
            "assistant_message": "Generation unavailable.",
            "intent_results": [],
            "citations": [],
            "pending_action": None,
        }


class FakeDatabase:
    def __init__(self, session: FakeSession):
        self.fake_session = session

    @asynccontextmanager
    async def session(self):
        yield self.fake_session


async def override_db() -> object:
    yield FakeSession()


def test_create_session_resolves_active_employee() -> None:
    app = create_app(Settings(_env_file=None))
    employee = Employee(
        employee_id="E101",
        name="Aarav Sharma",
        department="Engineering",
        is_active=True,
    )
    fake = FakeSession(employee=employee)
    app.state.database = FakeDatabase(fake)
    client = TestClient(app)
    response = client.post(
        "/api/v1/sessions",
        json={"employee_id": "E101"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["employee_id"] == "E101"
    assert body["is_active"] is True
    assert UUID(body["session_id"])
    assert body["thread_id"].startswith("thread-")


def test_create_session_rejects_unknown_employee() -> None:
    app = create_app(Settings(_env_file=None))

    app.state.database = FakeDatabase(FakeSession(employee=None))
    response = TestClient(app).post(
        "/api/v1/sessions",
        json={"employee_id": "UNKNOWN"},
    )

    assert response.status_code == 404


def test_chat_resolves_saved_session_without_employee_payload() -> None:
    app = create_app(Settings(_env_file=None))
    conversation = ConversationSession(
        session_id=UUID("11111111-1111-1111-1111-111111111111"),
        employee_id="E101",
        thread_id="thread-test",
        is_active=True,
    )

    app.state.database = FakeDatabase(FakeSession(conversation=conversation))
    app.state.rag_service = FakeRAG()
    app.state.graph_service = SimpleNamespace(
        rag=FakeRAG(),
        invoke=FakeGraph().invoke,
    )
    response = TestClient(app).post(
        "/api/v1/sessions/11111111-1111-1111-1111-111111111111/messages",
        json={"message": "What are the sick leave rules?"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "generation_unavailable"
    assert body["citations"] == []
    assert "employee_id" not in body


def test_chat_rejects_unknown_session() -> None:
    app = create_app(Settings(_env_file=None))

    app.state.database = FakeDatabase(FakeSession(conversation=None))
    app.state.rag_service = FakeRAG()
    response = TestClient(app).post(
        "/api/v1/sessions/22222222-2222-2222-2222-222222222222/messages",
        json={"message": "Policy question"},
    )

    assert response.status_code == 404


def test_chat_rejects_extra_employee_fields() -> None:
    app = create_app(Settings(_env_file=None))
    conversation = ConversationSession(
        session_id=UUID("11111111-1111-1111-1111-111111111111"),
        employee_id="E101",
        thread_id="thread-test",
        is_active=True,
    )

    response = TestClient(app).post(
        "/api/v1/sessions/11111111-1111-1111-1111-111111111111/messages",
        json={
            "message": "Policy question",
            "employee_id": "E101",
        },
    )

    assert response.status_code == 422


def test_chat_schema_accepts_awaiting_leave_pending_action():
    app = create_app(Settings(_env_file=None))
    conversation = ConversationSession(
        session_id=UUID("11111111-1111-1111-1111-111111111111"),
        employee_id="E101",
        thread_id="thread-test",
        is_active=True,
    )

    class AwaitingGraph(FakeGraph):
        async def invoke(self, **kwargs: object) -> dict[str, object]:
            return {
                "status": "awaiting_user_input",
                "assistant_message": "Please confirm the leave.",
                "intent_results": [],
                "citations": [],
                "pending_action": {
                    "type": "leave_confirmation",
                    "draft_id": "11111111-1111-1111-1111-111111111111",
                    "draft_version": 1,
                    "leave_type": "sick",
                    "start_date": "2027-01-04",
                    "days": 3,
                    "status": "PENDING_MEDICAL_DOC_REVIEW",
                    "allowed_actions": ["confirm", "modify", "cancel"],
                },
            }

    app.state.database = FakeDatabase(FakeSession(conversation=conversation))
    app.state.rag_service = FakeRAG()
    app.state.graph_service = SimpleNamespace(
        rag=FakeRAG(),
        invoke=AwaitingGraph().invoke,
    )
    response = TestClient(app).post(
        "/api/v1/sessions/11111111-1111-1111-1111-111111111111/messages",
        json={"message": "Apply for 3 days sick leave"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "awaiting_user_input"
    assert body["pending_action"]["allowed_actions"] == ["confirm", "modify", "cancel"]
