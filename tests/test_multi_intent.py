"""Acceptance scenarios 1 & 2 plus other multi-intent behaviour."""
from tests.helpers import (CONFIRM, NOT_FOUND, AppTestCase, ScriptedLLM, answer, apply, balance, plan,
                           policy, unsupported)


class MultiIntentTests(AppTestCase):
    def test_scenario_1_policy_plus_balance(self):
        self.make(ScriptedLLM(
            planner=[plan(policy("What is the sick leave carry-forward rule?"), balance(), employee_id="E101")],
            answers=[answer("Sick leave cannot be carried forward; unused days lapse on Dec 31.")]))
        r = self.chat("s1", "What is the sick leave carry-forward rule, and how many sick leaves do I have left? I'm E101")
        self.assertIn("leave_policy.md", r.reply)                  # citation
        self.assertIn("Sick: 8 day(s) available", r.reply)         # E101 has 8 sick days
        self.assertEqual(r.intents, ["policy_question", "check_balance"])

    def test_scenario_2_two_policy_answers_and_one_unavailable(self):
        self.make(ScriptedLLM(
            planner=[plan(policy("Can I work from abroad?"), policy("What are the December holidays?"),
                          policy("What is the CEO's salary?"))],
            answers=[answer("Up to 14 calendar days per year with approvals."),
                     answer("Dec 24 half day, Dec 25 and Dec 31 holidays."),
                     NOT_FOUND]))
        r = self.chat("s2", "Can I work from abroad, what are the December holidays, and what is the CEO's salary?")
        self.assertIn("wfh_policy.md", r.reply)
        self.assertIn("holiday_calendar.md", r.reply)
        self.assertIn("isn't available in the HR knowledge base", r.reply)
        self.assertEqual(r.reply.count("_Source:"), 2)             # the refusal has no fabricated source

    def test_policy_and_balance_run_even_when_apply_needs_more_info(self):
        self.make(ScriptedLLM(
            planner=[plan(policy("Can I work from abroad?"), balance(), apply("sick", "next Monday", 3), employee_id="E101")],
            answers=[answer("Up to 14 days.")]))
        r = self.chat("s3", "I'm E101: can I work abroad? my balance? and apply for 3 sick days next Monday")
        self.assertIn("Up to 14 days", r.reply)
        self.assertIn("Leave balances", r.reply)
        self.assertEqual(r.draft_status, "AWAITING_CONFIRMATION")  # write intent still needs confirmation
        self.assertIsNone(r.record)

    def test_balance_without_employee_id_still_answers_policy_and_asks_once(self):
        self.make(ScriptedLLM(planner=[plan(policy("Can I work from abroad?"), balance(), apply("sick", "next Monday", 3))],
                              answers=[answer("Up to 14 days.")]))
        r = self.chat("s4", "abroad? balance? apply 3 sick days next monday")
        self.assertIn("Up to 14 days", r.reply)
        self.assertEqual(r.reply.lower().count("employee id"), 2)  # one ask for balance, one gentle note
        self.assertIn("Once I have your employee ID", r.reply)

    def test_unsupported_request_does_not_disrupt_valid_intents(self):
        self.make(ScriptedLLM(
            planner=[plan(unsupported("Book a flight to Delhi"), policy("What is the hotel limit in Mumbai?"))],
            answers=[answer("Up to Rs 7,500/night in Tier-1 cities.")]))
        r = self.chat("s5", "Book me a flight to Delhi and what's the hotel limit in Mumbai?")
        self.assertIn("outside what I can do", r.reply)
        self.assertIn("7,500", r.reply)

    def test_policy_question_while_confirmation_pending_keeps_the_draft(self):
        self.make(ScriptedLLM(
            planner=[plan(apply("sick", "next Monday", 2), employee_id="E101"), plan(policy("Can I work from abroad?"))],
            answers=[answer("Up to 14 days.")]))
        self.chat("s6", "I'm E101, apply 2 sick days next monday")
        r = self.chat("s6", "unrelated: can I work from abroad?")
        self.assertEqual(r.draft_status, "AWAITING_CONFIRMATION")
        r = self.chat("s6", "confirm")
        self.assertIsNotNone(r.record)

    def test_malformed_planner_output_is_ignored_safely(self):
        self.make(ScriptedLLM(planner=[{"intents": [{"type": "drop_database"}, "junk", {"type": "greeting"}]}]))
        r = self.chat("s7", "hello")
        self.assertEqual(r.intents, ["greeting"])

    def test_greeting_alongside_request_does_not_prepend_welcome_blurb(self):
        self.make(ScriptedLLM(planner=[
            plan({"type": "greeting"}, balance(), employee_id="E104"),
            plan({"type": "greeting"}),
        ]))
        r = self.chat("s8", "Hi I am E104 and need to know the leave balance")
        self.assertIn("Leave balances for Priya Menon (E104)", r.reply)
        self.assertNotIn("Hi! I can answer questions", r.reply)
        r_greet = self.chat("s8", "Hi")
        self.assertIn("Hi! I can answer questions", r_greet.reply)
