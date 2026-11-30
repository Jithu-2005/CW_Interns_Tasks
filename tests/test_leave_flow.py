"""Acceptance scenarios 3, 4, 5 + confirmation / cancellation / slot-filling behaviour."""
from tests.helpers import CANCEL, CONFIRM, AppTestCase, ScriptedLLM, apply, balance, plan


class LeaveFlowTests(AppTestCase):
    def records(self, emp="E101"):
        return self.container.leave_service.list_requests(emp, 50)

    def test_scenario_3_balance_now_then_confirmation_required(self):
        self.make(ScriptedLLM(planner=[plan(balance(), apply("sick", "next Monday", 3), employee_id="E101")]))
        r = self.chat("a", "I'm E101. Check my leave balance and apply for 3 days of sick leave starting next Monday.")
        self.assertIn("Sick: 8 day(s) available", r.reply)                 # balance returned immediately
        self.assertIn("PENDING_MEDICAL_DOC_REVIEW", r.reply)                # flagged
        self.assertIn("Monday, 07 Dec 2026", r.reply)                       # date resolved deterministically
        self.assertIn('"confirm"', r.reply)                                 # explicit confirmation requested
        self.assertEqual(r.draft_status, "AWAITING_CONFIRMATION")
        self.assertEqual(self.records(), [])                                # nothing written yet

    def test_scenario_4_modify_invalidates_confirmation_then_confirm(self):
        self.make(ScriptedLLM(planner=[plan(apply("sick", "next Monday", 3), employee_id="E101"),
                                       plan(apply(days=2))]))
        self.chat("a", "I'm E101, apply for 3 days sick leave starting next Monday")
        r = self.chat("a", "Actually, make it 2 days instead.")
        self.assertIn("SUBMITTED", r.reply)
        self.assertNotIn("PENDING_MEDICAL", r.reply)                        # revalidated: 2 days -> SUBMITTED
        self.assertEqual(r.draft_status, "AWAITING_CONFIRMATION")           # fresh confirmation requested
        self.assertEqual(self.records(), [])                                # still nothing written
        planner_calls = self.llm.n("planner-llm")
        r = self.chat("a", "Confirm")                                       # fast path: no LLM needed
        self.assertEqual(self.llm.n("planner-llm"), planner_calls)
        rec = r.record
        self.assertEqual((rec.days, rec.status, rec.leave_type), (2, "SUBMITTED", "sick"))
        self.assertEqual(len(self.records()), 1)
        self.assertIsNone(r.draft_status)

    def test_scenario_5_over_balance_rejected_then_recovers_with_valid_days(self):
        self.make(ScriptedLLM(planner=[plan(apply("casual", None, 50), employee_id="E101"), plan(CONFIRM),
                                       plan(apply(None, "2026-12-09", 2))]))
        r = self.chat("a", "I'm E101. Apply for 50 days of casual leave.")
        self.assertIn("only 4 are available", r.reply)
        self.assertIn("Nothing has been submitted", r.reply)
        self.assertNotEqual(r.draft_status, "AWAITING_CONFIRMATION")
        self.assertEqual(self.records(), [])
        r = self.chat("a", "confirm")                                       # cannot confirm a rejected request
        self.assertIsNone(r.record)
        self.assertEqual(self.records(), [])
        # --- recovery: valid input continues the SAME draft (casual remembered) and can be submitted
        r = self.chat("a", "ok, 2 days from 2026-12-09")
        self.assertEqual(r.draft_status, "AWAITING_CONFIRMATION")
        self.assertIn("Casual", r.reply)
        rec = self.chat("a", "confirm").record
        self.assertEqual((rec.leave_type, rec.days, rec.status), ("casual", 2, "SUBMITTED"))
        self.assertEqual(len(self.records()), 1)

    def test_modification_that_breaks_a_rule_is_rejected_then_recovers(self):
        self.make(ScriptedLLM(planner=[plan(apply("sick", "next Monday", 2), employee_id="E101"), plan(apply(days=99)),
                                       plan(CONFIRM), plan(apply(days=1))]))
        self.chat("a", "I'm E101 apply 2 sick days next monday")
        r = self.chat("a", "make it 99 days")
        self.assertIn("only 8 are available", r.reply)
        self.assertNotEqual(r.draft_status, "AWAITING_CONFIRMATION")
        self.assertIsNone(self.chat("a", "confirm").record)
        self.assertEqual(self.records(), [])
        # --- recovery: a valid day count brings the draft back to confirmation, then it is recorded
        r = self.chat("a", "fine, 1 day")
        self.assertEqual(r.draft_status, "AWAITING_CONFIRMATION")
        rec = self.chat("a", "confirm").record
        self.assertEqual((rec.days, rec.start_date.isoformat()), (1, "2026-12-07"))

    def test_cancel_before_confirming_creates_no_record(self):
        self.make(ScriptedLLM(planner=[plan(apply("annual", "2026-12-14", 2), employee_id="E102"), plan(CONFIRM)]))
        self.chat("a", "I'm E102 apply 2 annual days from 2026-12-14")
        r = self.chat("a", "cancel")
        self.assertIn("No leave record was created", r.reply)
        self.assertIsNone(r.draft_status)
        self.assertEqual(self.records("E102"), [])
        self.assertIsNone(self.chat("a", "confirm").record)                 # nothing left to confirm

    def test_details_collected_across_turns_without_repeating(self):
        self.make(ScriptedLLM(planner=[plan(apply("casual", None, None)), plan(apply(days=2), employee_id="E105"),
                                       plan(apply(None, "2026-12-09", None))]))
        r = self.chat("a", "I want casual leave")
        self.assertIn("employee ID", r.reply)
        r = self.chat("a", "E105, 2 days")                                  # leave type remembered
        self.assertIn("start date", r.reply)
        self.assertNotIn("leave type", r.reply)
        r = self.chat("a", "starting 2026-12-09")                           # employee/type/days remembered
        self.assertEqual(r.draft_status, "AWAITING_CONFIRMATION")
        self.assertIn("E105", r.reply)
        self.assertIn("Casual", r.reply)

    def test_changing_employee_mid_confirmation_invalidates_it(self):
        self.make(ScriptedLLM(planner=[plan(apply("annual", "2026-12-14", 2), employee_id="E101"), plan(employee_id="E102")]))
        self.chat("a", "I'm E101 apply 2 annual days 2026-12-14")
        r = self.chat("a", "sorry, I'm actually E102")
        self.assertIn("E102", r.reply)
        self.assertEqual(r.draft_status, "AWAITING_CONFIRMATION")           # re-summarised for new employee
        self.assertEqual(self.chat("a", "confirm").record.employee_id, "E102")

    def test_duplicate_request_is_rejected_then_recovers_with_new_date(self):
        self.make(ScriptedLLM(planner=[plan(apply("annual", "2026-12-14", 2), employee_id="E101"),
                                       plan(apply("annual", "2026-12-14", 1)),
                                       plan(apply(None, "2026-12-21", None))]))
        self.chat("a", "I'm E101 apply 2 annual days 2026-12-14")
        self.assertIsNotNone(self.chat("a", "confirm").record)
        r = self.chat("a", "apply 1 annual day on 2026-12-14")
        self.assertIn("already exists", r.reply)
        self.assertNotEqual(r.draft_status, "AWAITING_CONFIRMATION")
        self.assertEqual(len(self.records()), 1)
        # --- recovery: only the date is re-asked; a new date succeeds
        self.assertIn("start date", r.reply)
        r = self.chat("a", "then 2026-12-21")
        self.assertEqual(r.draft_status, "AWAITING_CONFIRMATION")
        self.assertEqual(self.chat("a", "confirm").record.start_date.isoformat(), "2026-12-21")
        self.assertEqual(len(self.records()), 2)

    def test_past_and_unparseable_dates_then_recovers(self):
        self.make(ScriptedLLM(planner=[plan(apply("sick", "2026-11-01", 1), employee_id="E101"),
                                       plan(apply(None, "someday", None)),
                                       plan(apply(None, "2026-12-08", None))]))
        r = self.chat("a", "I'm E101 sick leave on 2026-11-01 for a day")
        self.assertIn("in the past", r.reply)
        r = self.chat("a", "someday")
        self.assertIn("couldn't understand the date", r.reply)
        self.assertEqual(self.records(), [])
        # --- recovery: a valid date completes the draft; confirm records it
        r = self.chat("a", "2026-12-08")
        self.assertEqual(r.draft_status, "AWAITING_CONFIRMATION")
        rec = self.chat("a", "confirm").record
        self.assertEqual((rec.leave_type, rec.start_date.isoformat(), rec.days), ("sick", "2026-12-08", 1))

    def test_balance_decreases_after_submission(self):
        self.make(ScriptedLLM(planner=[plan(apply("sick", "2026-12-08", 2), employee_id="E101"), plan(balance())]))
        self.chat("a", "I'm E101 sick 2 days 2026-12-08")
        self.chat("a", "confirm")
        r = self.chat("a", "what's my balance")
        self.assertIn("Sick: 6 day(s) available", r.reply)

    def test_second_request_cannot_exceed_remaining_balance(self):
        self.make(ScriptedLLM(planner=[plan(apply("sick", "2026-12-08", 2), employee_id="E102"),
                                       plan(apply("sick", "2026-12-15", 1))]))     # E102 only has 2 sick days
        self.chat("a", "I'm E102 sick 2 days 2026-12-08")
        self.chat("a", "confirm")
        r = self.chat("a", "another sick day on 2026-12-15")
        self.assertIn("only 0 are available", r.reply)
        # --- recovery: switching to a leave type with balance completes the same draft
        self.llm.queues["planner-llm"].append(plan(apply("annual", None, 1)))
        self.assertEqual(self.chat("a", "make it 1 annual day").draft_status, "AWAITING_CONFIRMATION")
        self.assertEqual(self.chat("a", "confirm").record.leave_type, "annual")

    def test_unsupported_leave_type_is_redirected(self):
        self.make(ScriptedLLM(planner=[plan(apply("maternity", "2026-12-14", 10), employee_id="E101")]))
        r = self.chat("a", "I'm E101 maternity leave from 2026-12-14 for 10 days")
        self.assertIn("HR portal", r.reply)
        self.assertEqual(self.records(), [])
        # --- recovery: a supported type keeps the date and goes on to a record
        self.llm.queues["planner-llm"].append(plan(apply("annual", None, 2)))
        self.assertEqual(self.chat("a", "annual, 2 days then").draft_status, "AWAITING_CONFIRMATION")
        self.assertEqual(self.chat("a", "confirm").record.start_date.isoformat(), "2026-12-14")

    def test_confirm_with_nothing_pending(self):
        self.make(ScriptedLLM(planner=[plan(CONFIRM)]))
        r = self.chat("a", "yes please do it")                              # no draft -> LLM path, then safe no-op
        self.assertIn("no pending leave request", r.reply)
        # --- recovery: a real request afterwards works normally
        self.llm.queues["planner-llm"].append(plan(apply("annual", "2026-12-14", 1), employee_id="E101"))
        self.chat("a", "I'm E101 1 annual day 2026-12-14")
        self.assertIsNotNone(self.chat("a", "confirm").record)

    def test_repeated_confirm_does_not_create_a_second_record(self):
        self.make(ScriptedLLM(planner=[plan(apply("annual", "2026-12-14", 2), employee_id="E101"), plan(CONFIRM)]))
        self.chat("a", "I'm E101 apply 2 annual days 2026-12-14")
        self.chat("a", "confirm")
        r = self.chat("a", "confirm")
        self.assertIsNone(r.record)
        self.assertEqual(len(self.records()), 1)
