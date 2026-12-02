'''Deterministic leave tools: employee directory, balances, validation, submission, status.

Nothing in this module calls an LLM - every business rule is plain code.
'''

from __future__ import annotations
import json
import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable
from app.leave.repository import (DuplicateLeaveError, InsufficientBalanceError, LeaveRecord, LeaveRepository)
log = logging.getLogger(__name__)
LEAVE_TYPES = ('annual', 'sick', 'casual')
STATUS_SUBMITTED = 'SUBMITTED'
STATUS_PENDING_MEDICAL = 'PENDING_MEDICAL_DOC_REVIEW'
SICK_MEDICAL_THRESHOLD_DAYS = 2
MAX_CASUAL_CONSECUTIVE_DAYS = 3

@dataclass(frozen=True)
class Violation:
    field: 'str'
    code: 'str'
    message: 'str'

@dataclass(frozen=True)
class Balance:
    base: 'int'
    booked: 'int'
    @property
    def available(self) -> int:
        return max(self.base - self.booked, 0)


class EmployeeDirectory:
    def __init__(self, employees_file: Path) -> None:
        data = json.loads(employees_file.read_text(encoding='utf-8'))
        self._by_id = {e['employee_id'].upper(): e for e in data}

    def get(self, employee_id: str | None) -> dict[str, Any] | None:
        return self._by_id.get((employee_id or '').upper())


def is_whole_positive(days: Any) -> bool:
    return isinstance(days, int) and not isinstance(days, bool) and days >= 1

def status_for(leave_type: str, days: int) -> str:
    if leave_type == 'sick' and days > SICK_MEDICAL_THRESHOLD_DAYS:
        return STATUS_PENDING_MEDICAL
    return STATUS_SUBMITTED

class LeaveService:
    def __init__(self, directory: EmployeeDirectory, repo: LeaveRepository, clock: Callable[[], date]=date.today) -> None:
        self.directory, self.repo, self.clock = directory, repo, clock

    def today(self) -> date:
        return self.clock()

    def get_balances(self, employee_id: str) -> dict[str, Balance]:
        emp = self.directory.get(employee_id)
        if not emp:
            raise KeyError(employee_id)
        return {t: Balance(int(emp['balances'].get(t, 0)), self.repo.committed_days(emp['employee_id'], t)) for t in LEAVE_TYPES}

    def get_request(self, request_id: str) -> LeaveRecord | None:
        return self.repo.get(request_id)

    def list_requests(self, employee_id: str) -> list[LeaveRecord]:
        return self.repo.list_for_employee(employee_id.upper())

    def validate(self, employee_id: str | None, leave_type: str | None, start_date: str | None, days: Any) -> list[Violation]:
        '''Validate every field that is currently known. Returns all violations (empty = OK so far).'''

        out = []
        emp = self.directory.get(employee_id) if employee_id else None
        if employee_id and not emp:
            out.append(Violation('employee_id', 'UNKNOWN_EMPLOYEE', f"I couldn't find employee ID {employee_id}."))
        days_ok = False
        if days is not None:
            if is_whole_positive(days):
                days_ok = True
            else:
                out.append(Violation('days', 'INVALID_DAYS', "Days must be a positive whole number (for example 1, 2, 3). Half-days aren't supported in chat."))
        parsed = None
        if start_date is not None:
            try:
                parsed = date.fromisoformat(start_date)
            except ValueError:
                out.append(Violation('start_date', 'INVALID_DATE', f"'{start_date}' is not a valid date."))
            else:
                if parsed < self.today():
                    out.append(Violation('start_date', 'PAST_DATE', f"The start date {parsed.isoformat()} is in the past. Leave can only start today or later; for retroactive entries please email hrops@company.internal with your manager CC'd."))
                    parsed = None
        if emp and leave_type in LEAVE_TYPES and days_ok:
            avail = self.get_balances(emp['employee_id'])[leave_type].available
            if days > avail:
                out.append(Violation('days', 'INSUFFICIENT_BALANCE', f'You asked for {days} day(s) of {leave_type} leave but only {avail} day(s) are available.'))
            elif leave_type == 'casual' and days > MAX_CASUAL_CONSECUTIVE_DAYS:
                out.append(Violation('days', 'CASUAL_LIMIT', f'Casual leave is capped at {MAX_CASUAL_CONSECUTIVE_DAYS} consecutive working days per request (leave_policy.md, section 4.3). Please use annual leave for longer absences.'))
        if emp and leave_type in LEAVE_TYPES and parsed and self.repo.duplicate_exists(emp['employee_id'], leave_type, parsed.isoformat()):
            out.append(Violation('start_date', 'DUPLICATE', f"A {leave_type} leave request for {emp['employee_id']} starting {parsed.isoformat()} already exists, so I can't create a duplicate."))
        return out

    def submit(self, employee_id: str, leave_type: str, start_date: str, days: int) -> LeaveRecord:
        '''Re-validate everything, then persist atomically. Raises ValueError with a user-safe message.'''

        problems = self.validate(employee_id, leave_type, start_date, days)
        if problems:
            raise ValueError(problems[0].message)
        emp = self.directory.get(employee_id)
        assert emp is not None
        try:
            record = self.repo.create(emp['employee_id'], leave_type, start_date, days, status_for(leave_type, days), int(emp['balances'][leave_type]))
        except DuplicateLeaveError:
            raise ValueError(f'A {leave_type} leave request starting {start_date} already exists for {employee_id}.') from None
        except InsufficientBalanceError as exc:
            raise ValueError(f'Only {exc.available} day(s) of {leave_type} leave are available.') from None
        log.info('leave created id=%s emp=%s type=%s start=%s days=%s status=%s', record.request_id, record.employee_id, leave_type, start_date, days, record.status)
        return record


