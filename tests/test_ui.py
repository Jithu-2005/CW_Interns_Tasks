"""Streamlit UI: the API client's error handling, plus a headless run of the page."""
import importlib.util
import json
import unittest
from pathlib import Path
from unittest import mock

import httpx

from ui.api_client import ApiClient, ApiError

APP = str(Path(__file__).resolve().parent.parent / "ui" / "streamlit_app.py")


def client_with(handler):
    return ApiClient("http://test", transport=httpx.MockTransport(handler))


class ApiClientTests(unittest.TestCase):
    def test_chat_sends_session_and_message(self):
        def handler(request):
            self.assertEqual(json.loads(request.content), {"session_id": "s1", "message": "hi"})
            return httpx.Response(200, json={"reply": "Hello"})

        self.assertEqual(client_with(handler).chat("s1", "hi")["reply"], "Hello")

    def test_failures_become_api_error_then_next_call_recovers(self):
        def refuse(request):
            raise httpx.ConnectError("refused", request=request)

        def slow(request):
            raise httpx.ReadTimeout("slow", request=request)

        outcomes = [refuse, slow, lambda r: httpx.Response(500, json={}),
                    lambda r: httpx.Response(200, text="not json"),
                    lambda r: httpx.Response(200, json={"messages": []})]
        client = client_with(lambda request: outcomes.pop(0)(request))
        for expected in ("Can't reach", "too long", "HTTP 500", "Can't reach"):
            with self.assertRaisesRegex(ApiError, expected):
                client.history("s1")
        self.assertEqual(client.history("s1"), [])

    def test_list_sessions_returns_sessions(self):
        def handler(request):
            self.assertEqual(request.url.path, "/sessions")
            return httpx.Response(200, json={"sessions": [
                {"session_id": "abc1234", "employee_id": "E102", "draft_status": None,
                 "preview": "I'm E102, Meera Nair", "updated_at": "2026-11-30T16:33:00+00:00"}
            ]})

        sessions = client_with(handler).list_sessions()
        self.assertEqual(len(sessions), 1)
        self.assertEqual(sessions[0]["session_id"], "abc1234")


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "streamlit not installed")
class StreamlitPageTests(unittest.TestCase):
    def test_chat_then_confirm_button(self):
        from streamlit.testing.v1 import AppTest

        sent = []

        def fake_chat(_self, session_id, message):
            sent.append(message)
            waiting = message != "confirm"
            return {"reply": "Please review" if waiting else "Recorded",
                    "draft_status": "AWAITING_CONFIRMATION" if waiting else None}

        with mock.patch.object(ApiClient, "history", lambda *a, **k: []), \
                mock.patch.object(ApiClient, "chat", fake_chat):
            app = AppTest.from_file(APP, default_timeout=30).run()
            app.chat_input[0].set_value("apply 2 sick days").run()
            next(b for b in app.button if b.label == "Confirm").click().run()

        self.assertFalse(app.exception)
        self.assertEqual(sent, ["apply 2 sick days", "confirm"])
        self.assertNotIn("Confirm", [b.label for b in app.button])
        self.assertEqual(app.chat_message[-1].markdown[0].value, "Recorded")

    def test_backend_down_shows_error_then_recovers(self):
        from streamlit.testing.v1 import AppTest

        def down(*_a, **_k):
            raise ApiError("Can't reach the HR assistant API.")

        with mock.patch.object(ApiClient, "history", down):
            app = AppTest.from_file(APP, default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertIn("Can't reach", app.error[0].value)
        with mock.patch.object(ApiClient, "history", lambda *a, **k: [{"role": "assistant", "content": "Back"}]):
            app.run()
        self.assertEqual(len(app.error), 0)
        self.assertEqual(app.chat_message[-1].markdown[0].value, "Back")

    def test_resume_previous_conversation_loads_history(self):
        from streamlit.testing.v1 import AppTest

        prev = [{
            "session_id": "641b9720000000000000000000000000",
            "employee_id": "E102",
            "draft_status": "AWAITING_CONFIRMATION",
            "preview": "I'm E102, Meera Nair",
            "updated_at": "2026-11-30T16:33:00+00:00",
        }]

        def fake_history(_self, session_id):
            if session_id == prev[0]["session_id"]:
                return [
                    {"role": "user", "content": "I'm E102, Meera Nair"},
                    {"role": "assistant", "content": "Please review your leave request."},
                ]
            return []

        with mock.patch.object(ApiClient, "list_sessions", lambda *a, **k: prev), \
                mock.patch.object(ApiClient, "history", fake_history):
            app = AppTest.from_file(APP, default_timeout=30).run()
            self.assertEqual(app.selectbox[0].options, ["I'm E102, Meera Nair · 641b972"])
            next(b for b in app.button if b.label == "Resume selected conversation").click().run()

        self.assertFalse(app.exception)
        self.assertEqual(app.chat_message[-1].markdown[0].value, "Please review your leave request.")
        self.assertIn("Confirm", [b.label for b in app.button])
