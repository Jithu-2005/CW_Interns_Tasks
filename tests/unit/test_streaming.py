"""Focused tests for OpenRouter token streaming, FastAPI SSE, and UI streaming client."""

from __future__ import annotations

import json
from types import SimpleNamespace
from uuid import uuid4

import httpx
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.core.config import Settings
from app.llm.openrouter import OpenRouterClient
from app.main import create_app
from ui.api_client import APIClient


def test_openrouter_stream_text_yields_tokens():
    sse_body = (
        'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
        "data: [DONE]\n\n"
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, text=sse_body)
    )
    client = OpenRouterClient(
        api_key=SecretStr("test-key"),
        model="z-ai/glm-5.3-flash",
        client=httpx.Client(transport=transport),
    )

    tokens = list(client.stream_text(system="sys", prompt="hi"))
    assert tokens == ["Hello", " world"]


def test_ui_api_client_stream_message_parses_sse_events():
    sse_body = (
        'event: status\ndata: {"stage":"retrieving","message":"Retrieving..."}\n\n'
        'event: sources\ndata: {"citations":[{"label":"S1"}]}\n\n'
        'event: token\ndata: {"token":"Answer"}\n\n'
        'event: done\ndata: {"status":"ok","assistant_message":"Answer"}\n\n'
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, text=sse_body)
    )
    api = APIClient("http://testserver", transport=transport)
    events = list(api.stream_message(str(uuid4()), "hello"))
    assert [e["event"] for e in events] == ["status", "sources", "token", "done"]
    assert events[2]["data"]["token"] == "Answer"


def test_fastapi_chat_stream_returns_503_without_database():
    app = create_app(Settings(database_url=None))
    client = TestClient(app)
    resp = client.post(
        "/api/chat/stream",
        json={"session_id": str(uuid4()), "message": "hello"},
    )
    assert resp.status_code == 503
    assert resp.json()["detail"] == "PostgreSQL is unavailable."


def test_fastapi_chat_stream_emits_sse_events(monkeypatch):
    app = create_app(Settings(database_url=None))
    session_id = uuid4()

    class _FakeDBSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

    class _FakeDB:
        def session(self):
            return _FakeDBSession()

    class _FakeSessionService:
        def __init__(self, db):
            pass

        async def resolve(self, sid):
            return SimpleNamespace(thread_id="thread-1", employee_id="EMP001")

    class _FakeGraphService:
        def __init__(self, **kwargs):
            self.rag = kwargs.get("rag")

        async def initialize(self):
            pass

        async def stream(self, **kwargs):
            yield {"event": "status", "data": {"stage": "retrieving", "message": "Retrieving..."}}
            yield {"event": "sources", "data": {"citations": [{"label": "S1"}]}}
            yield {"event": "token", "data": {"token": "Sick leave lapses."}}
            yield {"event": "done", "data": {"status": "ok", "assistant_message": "Sick leave lapses."}}

    import app.api.routes.chat as chat_route

    async def _fake_get_rag(request):
        return SimpleNamespace()

    app.state.database = _FakeDB()
    monkeypatch.setattr(chat_route, "SessionService", _FakeSessionService)
    monkeypatch.setattr(chat_route, "GraphService", _FakeGraphService)
    monkeypatch.setattr(chat_route, "get_rag_service", _fake_get_rag)

    client = TestClient(app)
    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"session_id": str(session_id), "message": "Can sick leave carry forward?"},
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        body = "".join(resp.iter_text())

    assert "event: status" in body
    assert "event: sources" in body
    assert "event: token" in body
    assert "event: done" in body
    assert json.dumps({"token": "Sick leave lapses."}) in body


def test_openrouter_stream_closes_http_stream_on_early_stop():
    closed = False

    class _TrackingStream(httpx.SyncByteStream):
        def __init__(self) -> None:
            self._chunks = [
                b'data: {"choices":[{"delta":{"content":"First"}}]}\n\n',
                b'data: {"choices":[{"delta":{"content":"Second"}}]}\n\n',
                b"data: [DONE]\n\n",
            ]

        def __iter__(self):
            yield from self._chunks

        def close(self) -> None:
            nonlocal closed
            closed = True

    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, stream=_TrackingStream())
    )
    client = OpenRouterClient(
        api_key=SecretStr("test-key"),
        model="z-ai/glm-5.3-flash",
        client=httpx.Client(transport=transport),
    )

    gen = client.stream_text(system="sys", prompt="hi")
    first = next(gen)
    gen.close()

    assert first == "First"
    assert closed is True


def test_concurrent_sessions_are_isolated(monkeypatch):
    app = create_app(Settings(database_url=None))
    sid_a = uuid4()
    sid_b = uuid4()

    class _FakeDBSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

    class _FakeDB:
        def session(self):
            return _FakeDBSession()

    class _FakeSessionService:
        def __init__(self, db):
            pass

        async def resolve(self, sid):
            return SimpleNamespace(thread_id=f"thread-{sid}", employee_id="EMP001")

    class _FakeGraphService:
        def __init__(self, **kwargs):
            self.rag = kwargs.get("rag")

        async def initialize(self):
            pass

        async def stream(self, *, session_id, thread_id, employee_id, message):
            yield {"event": "token", "data": {"token": f"{thread_id}:{message}"}}
            yield {"event": "done", "data": {"status": "ok", "assistant_message": f"{thread_id}:{message}"}}

    import app.api.routes.chat as chat_route

    async def _fake_get_rag(request):
        return SimpleNamespace()

    app.state.database = _FakeDB()
    monkeypatch.setattr(chat_route, "SessionService", _FakeSessionService)
    monkeypatch.setattr(chat_route, "GraphService", _FakeGraphService)
    monkeypatch.setattr(chat_route, "get_rag_service", _fake_get_rag)

    client = TestClient(app)
    resp_a = client.post("/api/chat/stream", json={"session_id": str(sid_a), "message": "msg-a"})
    resp_b = client.post("/api/chat/stream", json={"session_id": str(sid_b), "message": "msg-b"})

    assert resp_a.status_code == 200
    assert resp_b.status_code == 200
    assert f"thread-{sid_a}:msg-a" in resp_a.text
    assert f"thread-{sid_b}:msg-b" not in resp_a.text
    assert f"thread-{sid_b}:msg-b" in resp_b.text
    assert f"thread-{sid_a}:msg-a" not in resp_b.text


def test_tracing_llm_client_streams_tokens_incrementally():
    from contextlib import contextmanager
    from app.llm.tracing import TracingLLMClient

    observations = []

    class _FakeLangfuse:
        @contextmanager
        def start_as_current_observation(self, **kwargs):
            observations.append(kwargs)
            yield

    sse_body = (
        'data: {"choices":[{"delta":{"content":"Tok1"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"Tok2"}}]}\n\n'
        "data: [DONE]\n\n"
    )
    transport = httpx.MockTransport(lambda req: httpx.Response(200, text=sse_body))
    raw_client = OpenRouterClient(
        api_key=SecretStr("test-key"),
        model="z-ai/glm-5.3-flash",
        client=httpx.Client(transport=transport),
    )
    traced = TracingLLMClient(raw_client, _FakeLangfuse())
    tokens = list(traced.stream_text(system="sys", prompt="hi"))
    assert tokens == ["Tok1", "Tok2"]
    assert observations and observations[0]["name"] == "openrouter.stream_text"


def test_contextual_followup_uses_history_without_rag_search():
    import asyncio
    from app.graph.classifier import DeterministicIntentClassifier
    from app.graph.context import GraphContext
    from app.graph.workflow import build_read_only_graph
    from app.llm.client import LLMResponse

    rag_calls = []

    class _FakeLLM:
        def stream_text(self, *, system: str, prompt: str, max_tokens: int = 800):
            assert "Unused sick leave lapses on December 31" in prompt
            yield "Short summary: "
            yield "Sick leave lapses Dec 31."

        def complete_text(self, *, system: str, prompt: str, max_tokens: int = 800):
            return LLMResponse(text="Short summary: Sick leave lapses Dec 31.")

    class _FakeRAG:
        llm = _FakeLLM()

        def answer(self, message: str, *, on_token=None):
            rag_calls.append(message)
            text = "Unused sick leave lapses on December 31 [S1]."
            if on_token is not None:
                on_token(text)
            return {"status": "completed", "assistant_message": text, "citations": []}

    graph = build_read_only_graph()
    context = GraphContext(
        employee_id="E101",
        session_id=uuid4(),
        thread_id="thread-followup",
        rag=_FakeRAG(),
        database=None,
        classifier=DeterministicIntentClassifier(),
    )
    config = {"configurable": {"thread_id": "thread-followup"}}

    async def _run():
        await graph.ainvoke(
            {
                "messages": [],
                "current_user_message": "What is the sick leave policy?",
                "current_turn_id": "1",
                "intent_results": {},
                "errors": (),
            },
            config=config,
            context=context,
        )
        streamed = []
        final_state = {}
        async for mode, chunk in graph.astream(
            {
                "messages": [],
                "current_user_message": "give me in short",
                "current_turn_id": "2",
                "intent_results": {},
                "errors": (),
            },
            config=config,
            context=context,
            stream_mode=["custom", "values"],
        ):
            if mode == "custom" and isinstance(chunk, dict) and chunk.get("type") == "token":
                streamed.append(chunk["token"])
            elif mode == "values" and isinstance(chunk, dict):
                final_state = chunk
        return streamed, final_state

    streamed, final_state = asyncio.run(_run())
    assert rag_calls == ["what is the sick leave policy?"]
    assert streamed == ["Short summary: ", "Sick leave lapses Dec 31."]
    assert final_state["final_response"] == "Short summary: Sick leave lapses Dec 31."
