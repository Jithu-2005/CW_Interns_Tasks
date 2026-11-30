"""PostgreSQL-specific behaviour: concurrency, the UNIQUE guard, rollback and unusual input."""
import threading
from datetime import date

from app.domain.leave_service import LeaveRejected
from app.domain.models import LeaveInput
from app.storage.leave_repo import DuplicateLeaveError
from tests.helpers import TODAY, AppTestCase, ScriptedLLM, plan

ROW = dict(employee_id="E101", leave_type="annual", start_date=date(2026, 12, 14), days=1, status="SUBMITTED")


class PostgresTests(AppTestCase):
    def submit_concurrently(self, requests):
        """Start all submissions at the same moment and return (records, rejections)."""
        barrier, ok, rejected, errors = threading.Barrier(len(requests)), [], [], []

        def worker(req):
            try:
                barrier.wait(timeout=10)
                ok.append(self.container.leave_service.submit(req, TODAY))
            except LeaveRejected as exc:
                rejected.append(exc)
            except Exception as exc:  # surfaced by the assertion below
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(r,)) for r in requests]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertEqual(errors, [])
        return ok, rejected

    def test_concurrent_submissions_cannot_overspend_balance(self):
        self.make()
        # E102 has 2 sick days. Eight different dates, so only the balance rule can stop them.
        reqs = [LeaveInput("E102", "sick", date(2026, 12, d), 1) for d in range(7, 15)]
        ok, rejected = self.submit_concurrently(reqs)
        self.assertEqual((len(ok), len(rejected)), (2, 6))
        self.assertEqual(self.container.leave_service.get_balances("E102")["sick"].available, 0)

    def test_concurrent_duplicates_create_one_record(self):
        self.make()
        ok, rejected = self.submit_concurrently([LeaveInput("E101", "annual", date(2026, 12, 14), 1)] * 6)
        self.assertEqual((len(ok), len(rejected)), (1, 5))

    def test_unique_constraint_leaves_transaction_usable(self):
        self.make()
        repo = self.container.leave_service.repo
        with self.container.db.tx() as conn:
            repo.insert(conn, **ROW)
            with self.assertRaises(DuplicateLeaveError):
                repo.insert(conn, **ROW)
            self.assertEqual(repo.committed_days(conn, "E101", "annual"), 1)  # not "aborted"

    def test_failed_transaction_rolls_back_then_next_write_succeeds(self):
        self.make()
        repo = self.container.leave_service.repo
        with self.assertRaises(RuntimeError):
            with self.container.db.tx() as conn:
                repo.insert(conn, **ROW)
                raise RuntimeError("boom")
        self.assertEqual(self.container.leave_service.list_requests("E101"), [])
        self.container.leave_service.submit(LeaveInput("E101", "annual", date(2026, 12, 14), 1), TODAY)
        self.assertEqual(len(self.container.leave_service.list_requests("E101")), 1)

    def test_nul_characters_do_not_break_persistence(self):
        self.make(ScriptedLLM(planner=[plan({"type": "unsupported", "text": "bad\x00text"})]))
        self.chat("s", "hi\x00there")
        history = self.container.sessions.recent_messages("s", 10)
        self.assertEqual([m["role"] for m in history], ["user", "assistant"])
        self.assertEqual(history[0]["content"], "hithere")
