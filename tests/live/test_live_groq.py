"""OPTIONAL end-to-end checks against the REAL Groq model (and Langfuse if keys are set).
Run with:  GROQ_API_KEY=... python -m unittest tests.live.test_live_groq -v
Skipped automatically when no key is configured. LLM output varies, so assertions are deliberately loose."""
import os
import unittest

from tests.helpers import AppTestCase

KEY = os.getenv("GROQ_API_KEY")


@unittest.skipUnless(KEY, "GROQ_API_KEY not set")
class LiveGroqTests(AppTestCase):
    def setUp(self):
        super().setUp()
        import dataclasses
        self.settings = dataclasses.replace(
            self.settings, groq_api_key=KEY, llm_max_retries=3, retriever_backend="chroma"
        )
        from app.container import build_container
        from tests.helpers import TODAY
        self.container = build_container(self.settings, None, today_fn=lambda: TODAY)
        self.addCleanup(self.container.close)
        self.orch = self.container.orchestrator

    def test_scenario_1(self):
        r = self.chat("l1", "I'm E101. What is the sick leave carry-forward rule, and how many sick leaves do I have left?")
        self.assertIn("leave_policy.md", r.reply)
        self.assertIn("Sick: 8", r.reply)

    def test_scenario_2(self):
        r = self.chat("l2", "Can I work from abroad, what are the December holidays, and what is the CEO's salary?")
        self.assertIn("wfh_policy.md", r.reply)
        self.assertIn("holiday_calendar.md", r.reply)
        self.assertIn("isn't available", r.reply)

    def test_scenarios_3_4_5(self):
        r = self.chat("l3", "I'm E101. Check my leave balance and apply for 3 days of sick leave starting next Monday.")
        self.assertIn("PENDING_MEDICAL_DOC_REVIEW", r.reply)
        r = self.chat("l3", "Actually, make it 2 days instead.")
        self.assertNotIn("PENDING_MEDICAL", r.reply)
        self.assertEqual(self.chat("l3", "Confirm").record.status, "SUBMITTED")
        self.assertIn("available", self.chat("l5", "I'm E101, apply for 50 days of casual leave.").reply)
