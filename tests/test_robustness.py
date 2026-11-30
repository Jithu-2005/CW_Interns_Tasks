"""Session isolation, persistence across restart (scenario 6), and graceful failure handling."""
from unittest import mock

from app.llm.client import LLMError
from tests.helpers import CONFIRM, AppTestCase, ScriptedLLM, apply, balance, plan, policy, status, answer


class PersistenceTests(AppTestCase):
    def test_scenario_6_record_survives_restart(self):
        self.make(ScriptedLLM(planner=[plan(apply("sick", "next Monday", 2), employee_id="E101")]))
        self.chat("s", "I'm E101 sick 2 days next Monday")
        rid = self.chat("s", "confirm").record.request_id

        # --- "restart": brand-new process, new session, same database file -----------------------
        self.make(ScriptedLLM(planner=[plan(status(rid), employee_id="E101")]))
        r = self.chat("brand-new-session", f"I'm E101, what's the status of {rid}?")
        self.assertIn(rid, r.reply)
        self.assertIn("SUBMITTED", r.reply)
        self.assertEqual(self.container.leave_service.get_request(rid).days, 2)

    def test_status_without_id_uses_last_request_then_employee_history(self):
        self.make(ScriptedLLM(planner=[plan(apply("annual", "2026-12-14", 1), employee_id="E101"), plan(status())]))
        self.chat("s", "I'm E101 1 annual day 2026-12-14")
        rid = self.chat("s", "confirm").record.request_id
        self.assertIn(rid, self.chat("s", "status of my request?").reply)

    def test_pending_confirmation_survives_restart(self):
        self.make(ScriptedLLM(planner=[plan(apply("annual", "2026-12-14", 1), employee_id="E101")]))
        self.chat("s", "I'm E101 1 annual day 2026-12-14")
        self.make(ScriptedLLM())                                          # restart; confirm needs no LLM
        self.assertIsNotNone(self.chat("s", "confirm").record)

    def test_cannot_read_another_employees_request(self):
        self.make(ScriptedLLM(planner=[plan(apply("annual", "2026-12-14", 1), employee_id="E101")]))
        self.chat("s1", "I'm E101 1 annual day 2026-12-14")
        rid = self.chat("s1", "confirm").record.request_id
        self.llm.queues["planner-llm"].append(plan(status(rid), employee_id="E102"))
        r = self.chat("s2", f"I'm E102, status of {rid}")
        self.assertIn("couldn't find any leave requests", r.reply)
        # --- recovery: the owner can still read it
        self.llm.queues["planner-llm"].append(plan(status(rid), employee_id="E101"))
        self.assertIn("SUBMITTED", self.chat("s3", f"I'm E101, status of {rid}").reply)

    def test_status_requires_employee_id_then_recovers(self):
        self.make(ScriptedLLM(planner=[plan(apply("annual", "2026-12-14", 1), employee_id="E101")]))
        self.chat("s1", "I'm E101 1 annual day 2026-12-14")
        rid = self.chat("s1", "confirm").record.request_id
        self.llm.queues["planner-llm"] += [plan(status(rid)), plan(status(rid), employee_id="E101")]
        r = self.chat("anon", "status of my leave?")
        self.assertIn("employee ID", r.reply)
        self.assertNotIn("SUBMITTED", r.reply)
        self.assertIn("SUBMITTED", self.chat("anon", f"I'm E101, status of {rid}").reply)

    def test_switching_employee_hides_previous_last_request(self):
        self.make(ScriptedLLM(planner=[plan(apply("annual", "2026-12-14", 1), employee_id="E101")]))
        self.chat("s", "I'm E101 1 annual day 2026-12-14")
        rid = self.chat("s", "confirm").record.request_id
        self.llm.queues["planner-llm"] += [plan(status(), employee_id="E102"), plan(status(), employee_id="E101")]
        self.assertNotIn(rid, self.chat("s", "I'm E102, status of my request?").reply)
        self.assertIn(rid, self.chat("s", "I'm E101 again, status?").reply)


class IsolationTests(AppTestCase):
    def test_sessions_do_not_share_state(self):
        self.make(ScriptedLLM(planner=[plan(apply("sick", "2026-12-08", 2), employee_id="E101"), plan(balance()), plan(CONFIRM)]))
        self.chat("A", "I'm E101 sick 2 days 2026-12-08")                 # session A has a pending draft + employee
        r = self.chat("B", "what's my balance?")                          # session B knows nothing about A
        self.assertIn("employee ID", r.reply)
        self.assertIsNone(r.draft_status)
        self.assertIsNone(self.chat("B", "confirm").record)               # B cannot confirm A's draft
        self.assertIsNotNone(self.chat("A", "confirm").record)            # A still can


class FailureHandlingTests(AppTestCase):
    def test_planner_outage_returns_friendly_message(self):
        self.make(ScriptedLLM(planner=[LLMError("boom")]))
        r = self.chat("s", "hello there")
        self.assertIn("trouble reaching my language model", r.reply)
        self.assertNotIn("Traceback", r.reply)

    def test_confirm_still_works_during_llm_outage(self):
        self.make(ScriptedLLM(planner=[plan(apply("annual", "2026-12-14", 1), employee_id="E101"), LLMError("down")]))
        self.chat("s", "I'm E101 1 annual day 2026-12-14")
        self.assertIsNotNone(self.chat("s", "yes").record)

    def test_policy_llm_failure_degrades_only_that_answer(self):
        self.make(ScriptedLLM(planner=[plan(policy("Can I work from abroad?"), balance(), employee_id="E101")],
                              answers=[LLMError("rate limited")]))
        r = self.chat("s", "abroad? and my balance? I'm E101")
        self.assertIn("couldn't reach the language model", r.reply)
        self.assertIn("Leave balances", r.reply)

    def test_unexpected_exception_is_hidden_from_user(self):
        self.make(ScriptedLLM(planner=[plan(balance(), employee_id="E101")]))
        self.container.leave_service.get_balances = lambda *_: 1 / 0
        r = self.chat("s", "balance E101")
        self.assertIn("something went wrong", r.reply)
        self.assertNotIn("ZeroDivision", r.reply)

    def test_one_failing_tool_does_not_hide_other_answers(self):
        # Task 1 review: tool errors other than input errors were not caught. Here the balance
        # tool crashes but the policy answer and the leave draft in the same message still work.
        self.make(ScriptedLLM(
            planner=[plan(policy("Can I work from abroad?"), balance(), apply("sick", "next Monday", 2),
                          employee_id="E101")],
            answers=[answer("Up to 14 days.")]))
        self.container.leave_service.get_balances = lambda *_: 1 / 0
        r = self.chat("s", "abroad? balance? and 2 sick days next monday, I'm E101")
        self.assertIn("Up to 14 days", r.reply)
        self.assertIn("something went wrong while trying to check your leave balance", r.reply)
        self.assertEqual(r.draft_status, "AWAITING_CONFIRMATION")
        self.assertNotIn("ZeroDivision", r.reply)

    def test_session_load_failure_does_not_wipe_saved_state(self):
        self.make(ScriptedLLM(planner=[plan(apply("annual", "2026-12-14", 1), employee_id="E101")]))
        self.chat("s", "I'm E101 1 annual day 2026-12-14")
        sessions = self.orch.sessions
        real_load = sessions.load
        sessions.load = lambda *_: 1 / 0                                  # transient DB failure
        r = self.chat("s", "confirm")
        self.assertIn("something went wrong", r.reply)
        sessions.load = real_load                                         # DB back
        self.assertIsNotNone(self.chat("s", "confirm").record)            # draft was NOT overwritten

    def test_invalid_inputs(self):
        self.make(ScriptedLLM(planner=[plan(balance(), employee_id="E999")]))
        self.assertIn("couldn't find an employee", self.chat("s", "balance E999").reply)
        self.assertIn("Hi!", self.chat("s", "   ").reply)                 # empty message -> greeting, no crash
        # --- recovery: a valid ID in the same session works
        self.llm.queues["planner-llm"].append(plan(balance(), employee_id="E101"))
        self.assertIn("Leave balances", self.chat("s", "balance E101").reply)

    def test_write_flow_failure_keeps_read_answers_then_recovers(self):
        self.make(ScriptedLLM(planner=[plan(balance(), apply("sick", "next Monday", 2), employee_id="E101"),
                                       plan(apply("sick", "next Monday", 2))]))
        service = self.container.leave_service
        real_validate = service.validate
        service.validate = lambda *_: 1 / 0
        r = self.chat("s", "I'm E101, balance and 2 sick days next monday")
        self.assertIn("Leave balances", r.reply)
        self.assertIn("something went wrong while processing your leave request", r.reply)
        self.assertNotIn("ZeroDivision", r.reply)
        service.validate = real_validate
        self.assertEqual(self.chat("s", "try again").draft_status, "AWAITING_CONFIRMATION")
        self.assertIsNotNone(self.chat("s", "confirm").record)

    def test_turn_scores_are_recorded(self):
        self.make(ScriptedLLM(planner=[plan(apply("annual", "2026-12-14", 1), employee_id="E101"), LLMError("down")]))
        calls = []
        with mock.patch("app.agent.orchestrator.observability.score_trace",
                        lambda name, val, **kw: calls.append((name, val))):
            self.chat("s", "I'm E101 1 annual day 2026-12-14")
            self.chat("s", "confirm")
            self.chat("s2", "hello")
        self.assertIn(("turn_success", 1), calls)
        self.assertIn(("leave_submitted", 1), calls)
        self.assertIn(("turn_success", 0), calls)

    def test_employee_name_resolves_and_ignores_hallucinated_id(self):
        self.make(ScriptedLLM(planner=[
            plan(balance(), apply("sick", "2026-12-09", 3), employee_id="E101"),
            plan(employee_id="E101"),
        ]))
        r = self.chat("s", "I am Priya menon. Check my leave balance and apply for 3 days of sick leave starting 2026-12-09.")
        self.assertIn("Priya Menon (E104)", r.reply)
        self.assertNotIn("Aarav Sharma", r.reply)
        r2 = self.chat("s", "i am priya menon not aarav sharma")
        self.assertNotIn("Aarav Sharma", r2.reply)
