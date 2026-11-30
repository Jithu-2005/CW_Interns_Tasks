"""HTTP-layer tests. Skipped automatically when FastAPI/httpx are not installed."""
import importlib.util
import unittest

from tests.helpers import ScriptedLLM, apply, isolated_settings, plan

HAVE_FASTAPI = bool(importlib.util.find_spec("fastapi") and importlib.util.find_spec("httpx"))


@unittest.skipUnless(HAVE_FASTAPI, "fastapi/httpx not installed")
class ApiTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient

        from app.main import create_app

        settings = isolated_settings(self)
        self.llm = ScriptedLLM(planner=[plan(apply("annual", "2026-12-28", 2), employee_id="E101")])
        self.app = create_app(settings, self.llm)
        self.client = TestClient(self.app)
        self.client.__enter__()                       # runs the lifespan hook (builds the container)
        self.addCleanup(self.client.__exit__, None, None, None)

    def test_health(self):
        self.assertEqual(self.client.get("/health").json()["database"], "ok")

    def test_health_reports_database_outage_then_recovers(self):
        db = self.app.state.container.db
        real_ping = db.ping
        db.ping = lambda: 1 / 0
        r = self.client.get("/health")
        self.assertEqual((r.status_code, r.json()["database"]), (503, "unavailable"))
        db.ping = real_ping
        self.assertEqual(self.client.get("/health").status_code, 200)

    def test_chat_confirm_and_fetch_record(self):
        r = self.client.post("/chat", json={"message": "I'm E101 apply 2 annual days 2026-12-28"}).json()
        self.assertEqual(r["draft_status"], "AWAITING_CONFIRMATION")
        r2 = self.client.post("/chat", json={"message": "confirm", "session_id": r["session_id"]}).json()
        rid = r2["request_id"]
        self.assertTrue(rid)
        got = self.client.get(f"/leave-requests/{rid}")
        self.assertEqual(got.status_code, 200)
        self.assertEqual(got.json()["status"], "SUBMITTED")
        self.assertEqual(self.client.get("/leave-requests/LR-NOPE0000").status_code, 404)

    def test_validation_errors_are_422_not_500(self):
        self.assertEqual(self.client.post("/chat", json={"message": ""}).status_code, 422)
        self.assertEqual(self.client.post("/chat", json={"message": "hi", "session_id": "bad id!"}).status_code, 422)

    def test_chat_internal_error_is_clean_json_500(self):
        # Task 1 review: POST /chat had no try/except. A crash must give JSON, never a traceback.
        self.app.state.container.orchestrator.handle_turn = lambda *_: 1 / 0
        r = self.client.post("/chat", json={"message": "hello"})
        self.assertEqual(r.status_code, 500)
        self.assertIn("internal error", r.json()["detail"])
        self.assertNotIn("ZeroDivision", r.text)
        del self.app.state.container.orchestrator.handle_turn  # recovery: the real method is back
        self.assertEqual(self.client.post("/chat", json={"message": "I'm E101 2 annual days"}).status_code, 200)

    def test_history_endpoint_returns_conversation(self):
        sid = self.client.post("/chat", json={"message": "I'm E101 apply 2 annual days 2026-12-28"}).json()["session_id"]
        h = self.client.get(f"/sessions/{sid}/messages").json()
        self.assertEqual([m["role"] for m in h["messages"]], ["user", "assistant"])
        self.assertIn("E101", h["messages"][0]["content"])
        self.assertEqual(self.client.get("/sessions/unknown-session/messages").json()["messages"], [])
        self.assertEqual(self.client.get("/sessions/bad id!/messages").status_code, 422)

    def test_sessions_endpoint_lists_saved_conversations(self):
        self.assertEqual(self.client.get("/sessions").json()["sessions"], [])
        sid = self.client.post("/chat", json={"message": "I'm E101 apply 2 annual days 2026-12-28"}).json()["session_id"]
        listed = self.client.get("/sessions").json()["sessions"]
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["session_id"], sid)
        self.assertEqual(listed[0]["employee_id"], "E101")
        self.assertEqual(listed[0]["draft_status"], "AWAITING_CONFIRMATION")
        self.assertIn("I'm E101", listed[0]["preview"])
