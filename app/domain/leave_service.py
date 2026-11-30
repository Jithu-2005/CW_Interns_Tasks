"""Leave tools: balances, validation, submission, status.  These are the ONLY code paths that
read or write leave data - the LLM never touches the database.

Tool catalogue (each method below carries a full docstring):
    tool.get_balances   -> LeaveService.get_balances(employee_id)          read-only
    tool.validate_leave -> LeaveService.validate(req, today)               read-only
    tool.submit_leave   -> LeaveService.submit(req, today)                 WRITES leave_requests
    tool.get_request    -> LeaveService.get_request(request_id)            read-only
    tool.list_requests  -> LeaveService.list_requests(employee_id, limit)  read-only
"""
from __future__ import annotations

import logging
from datetime import date
from typing import Optional

from app import observability
from app.config import Settings
from app.domain import rules
from app.domain.employees import EmployeeDirectory
from app.domain.models import SUPPORTED_LEAVE_TYPES, BalanceInfo, LeaveInput, LeaveRecord
from app.storage.db import Database
from app.storage.leave_repo import DuplicateLeaveError, LeaveRepository

log = logging.getLogger("domain.leave_service")
observe = observability.observe


class LeaveRejected(Exception):
    """Raised by `submit` when re-validation inside the write transaction fails.

    Attributes:
        result: The ValidationResult whose violations explain the rejection.
    """

    def __init__(self, result: rules.ValidationResult):
        """Keep the validation result and build a readable message from its violations."""
        super().__init__("; ".join(v.message for v in result.violations))
        self.result = result


class LeaveService:
    """Deterministic leave tools used by the agent. Owns all reads and writes of leave data."""

    def __init__(self, db: Database, repo: LeaveRepository, employees: EmployeeDirectory, settings: Settings):
        """Wire the service to its database, repository, employee directory and settings."""
        self.db, self.repo, self.employees, self.settings = db, repo, employees, settings

    
    @observe(name="tool.get_balances")
    def get_balances(self, employee_id: str) -> Optional[dict[str, BalanceInfo]]:
        """Tool `get_balances`: current leave balance for each supported leave type.

        Balance = annual allotment from employees.json minus days already used by active
        (SUBMITTED / PENDING_MEDICAL_DOC_REVIEW) requests in PostgreSQL.

        Args:
            employee_id: Employee ID such as "E101" (case-insensitive).

        Returns:
            {"annual": BalanceInfo, "sick": BalanceInfo, "casual": BalanceInfo}, or None if the
            employee does not exist.

        Raises:
            psycopg.Error: On database failure. The orchestrator's per-intent boundary catches it.

        Side effects:
            None (read-only).
        """
        emp = self.employees.get(employee_id)
        if emp is None:
            return None
        with self.db.read() as conn:
            out = {
                lt: BalanceInfo(emp.balances.get(lt, 0), self.repo.committed_days(conn, emp.employee_id, lt))
                for lt in SUPPORTED_LEAVE_TYPES
            }
        log.info("tool=get_balances employee=%s -> %s", emp.employee_id, {k: v.available for k, v in out.items()})
        return out

    @observe(name="tool.get_request")
    def get_request(self, request_id: str) -> Optional[LeaveRecord]:
        """Tool `get_request`: fetch one leave request by its ID.

        Args:
            request_id: ID such as "LR-1A2B3C4D" (case-insensitive).

        Returns:
            The LeaveRecord, or None if no such request exists. Ownership is NOT checked here;
            the orchestrator hides other employees' records.

        Raises:
            psycopg.Error: On database failure.

        Side effects:
            None (read-only).
        """
        with self.db.read() as conn:
            rec = self.repo.get(conn, request_id)
        log.info("tool=get_request id=%s found=%s", request_id, rec is not None)
        return rec

    @observe(name="tool.list_requests")
    def list_requests(self, employee_id: str, limit: int = 5) -> list[LeaveRecord]:
        """Tool `list_requests`: an employee's most recent leave requests, newest first.

        Args:
            employee_id: Employee ID such as "E101" (case-insensitive).
            limit: Maximum number of records to return (default 5).

        Returns:
            A list of LeaveRecord. Empty if the employee has no requests.

        Raises:
            psycopg.Error: On database failure.

        Side effects:
            None (read-only).
        """
        emp_id = (employee_id or "").strip().upper()
        with self.db.read() as conn:
            recs = self.repo.list_for_employee(conn, emp_id, limit)
        log.info("tool=list_requests employee=%s -> %d record(s)", emp_id, len(recs))
        return recs

    
    def _evaluate(self, conn, req: LeaveInput, today: date) -> rules.ValidationResult:
        """Gather the facts the rules need (balance, duplicate) on `conn`, then run `rules.validate`.

        Shared by `validate` (read connection) and `submit` (inside the write transaction), so both
        paths apply exactly the same rules.
        """
        emp = self.employees.get(req.employee_id)
        if req.employee_id is not None and emp is None:
            return rules.ValidationResult((rules.Violation(
                rules.UNKNOWN_EMPLOYEE, "employee_id", f"I couldn't find employee '{req.employee_id}'."),))
        available = None
        duplicate = False
        if emp and req.leave_type in SUPPORTED_LEAVE_TYPES:
            used = self.repo.committed_days(conn, emp.employee_id, req.leave_type)
            available = max(emp.balances.get(req.leave_type, 0) - used, 0)
            if req.start_date is not None:
                duplicate = self.repo.exists(conn, emp.employee_id, req.leave_type, req.start_date)
        return rules.validate(
            req, today=today, available=available, duplicate=duplicate,
            enforce_casual_cap=self.settings.enforce_casual_cap, casual_cap_days=self.settings.casual_cap_days,
        )

    @observe(name="tool.validate_leave")
    def validate(self, req: LeaveInput, today: date) -> rules.ValidationResult:
        """Tool `validate_leave`: run all business rules against a full or partial draft.

        Called on every draft change, so "50 days of casual leave" is rejected before the user
        is even asked for a date.

        Args:
            req: Leave draft. Any of employee_id / leave_type / start_date / days may be None.
            today: Current date in the app timezone (injected for testability).

        Returns:
            ValidationResult. `.ok` is False with violations (codes such as DAYS_EXCEED_BALANCE,
            START_DATE_PAST, DUPLICATE_REQUEST, UNKNOWN_EMPLOYEE). `.status` is set only when
            the draft is complete and valid.

        Raises:
            psycopg.Error: On database failure.

        Side effects:
            None (read-only). Nothing is written, even when validation passes.
        """
        with self.db.read() as conn:
            result = self._evaluate(conn, req, today)
        log.info("tool=validate_leave req=%s ok=%s codes=%s status=%s", req, result.ok,
                 [v.code for v in result.violations], result.status)
        return result

    @observe(name="tool.submit_leave")
    def submit(self, req: LeaveInput, today: date) -> LeaveRecord:
        """Tool `submit_leave`: create a leave record. Only called after explicit user confirmation.

        Takes a per-employee advisory lock, then re-runs every rule inside the same transaction, so
        a balance or duplicate check cannot race another writer. The UNIQUE constraint is the final guard.

        Args:
            req: A COMPLETE leave request (all four fields set).
            today: Current date in the app timezone.

        Returns:
            The persisted LeaveRecord (new "LR-XXXXXXXX" id, status SUBMITTED or
            PENDING_MEDICAL_DOC_REVIEW).

        Raises:
            ValueError: If `req` is incomplete (programming error; the flow never does this).
            LeaveRejected: If any rule fails at write time (e.g. balance used up meanwhile, duplicate).
            psycopg.Error: On database failure (the transaction is rolled back).

        Side effects:
            WRITES one row to `leave_requests` on success. Writes nothing on any failure.
        """
        if not req.complete:
            raise ValueError("cannot submit an incomplete leave request")
        with self.db.tx() as conn:
            self.repo.lock_employee(conn, req.employee_id)
            result = self._evaluate(conn, req, today)
            if not result.ok:
                raise LeaveRejected(result)
            try:
                rec = self.repo.insert(
                    conn, employee_id=req.employee_id.upper(), leave_type=req.leave_type,
                    start_date=req.start_date, days=int(req.days), status=result.status)
            except DuplicateLeaveError:  
                raise LeaveRejected(self._evaluate(conn, req, today)) from None
        log.info("tool=submit_leave created %s status=%s", rec.request_id, rec.status)
        return rec
