"""Deterministic business rules. PURE functions: no I/O, no LLM, no clock (today is injected).

Business rules from the task brief:
  1. days: positive whole number, <= available balance for that leave type
  2. start_date: valid and not in the past
  3. sick leave > 2 consecutive days -> PENDING_MEDICAL_DOC_REVIEW, otherwise SUBMITTED
  4. no duplicate (employee, leave_type, start_date)
Plus one rule taken from the KB (HR-POL-001 section 4.3, FAQ Q3): casual leave max 3 days per request.

Rules run on whatever fields are present, so "Apply for 50 days of casual leave" is rejected
immediately - before the assistant even asks for a start date.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional

from app.domain.models import (
    SICK_MEDICAL_THRESHOLD_DAYS,
    STATUS_PENDING_MEDICAL,
    STATUS_SUBMITTED,
    SUPPORTED_LEAVE_TYPES,
    LeaveInput,
)

UNSUPPORTED_LEAVE_TYPE = "UNSUPPORTED_LEAVE_TYPE"
DAYS_NOT_POSITIVE_WHOLE = "DAYS_NOT_POSITIVE_WHOLE"
DAYS_EXCEED_BALANCE = "DAYS_EXCEED_BALANCE"
CASUAL_CAP_EXCEEDED = "CASUAL_CAP_EXCEEDED"
START_DATE_PAST = "START_DATE_PAST"
DUPLICATE_REQUEST = "DUPLICATE_REQUEST"
UNKNOWN_EMPLOYEE = "UNKNOWN_EMPLOYEE"


@dataclass(frozen=True)
class Violation:
    """One broken business rule."""

    code: str
    field: str  
    message: str


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating a leave draft."""

    violations: tuple[Violation, ...] = ()
    status: Optional[str] = None  

    @property
    def ok(self) -> bool:
        """True when no rule was broken."""
        return not self.violations


def validate(
    req: LeaveInput,
    *,
    today: date,
    available: Optional[int],
    duplicate: bool,
    enforce_casual_cap: bool = True,
    casual_cap_days: int = 3,
) -> ValidationResult:
    """Apply every business rule whose inputs are present (pure function: no I/O, no clock).

    Args:
        req: Full or partial leave request. Missing fields are skipped, not treated as errors.
        today: Injected "today" in the app timezone (keeps the rule testable).
        available: Remaining balance for `req.leave_type`, or None if unknown or not applicable.
        duplicate: True if a request with the same (employee, type, start_date) already exists.
        enforce_casual_cap: Whether the KB rule "casual leave max N days per request" applies.
        casual_cap_days: N for the rule above.

    Returns:
        ValidationResult with all violations found. `status` is set
        (SUBMITTED / PENDING_MEDICAL_DOC_REVIEW) only when the request is complete AND valid.
    """
    v: list[Violation] = []
    lt, days = req.leave_type, req.days

    if lt is not None and lt not in SUPPORTED_LEAVE_TYPES:
        v.append(Violation(
            UNSUPPORTED_LEAVE_TYPE, "leave_type",
            f"I can only process annual, sick or casual leave here; '{lt}' leave must be applied for "
            "through the HR portal / People Operations.",
        ))

    days_ok = False
    if days is not None:
        if days <= 0 or float(days) != int(days):
            v.append(Violation(DAYS_NOT_POSITIVE_WHOLE, "days",
                               f"Days must be a positive whole number (you asked for {days:g})."))
        else:
            days_ok = True

    if days_ok and lt in SUPPORTED_LEAVE_TYPES:
        if available is not None and days > available:
            v.append(Violation(
                DAYS_EXCEED_BALANCE, "days",
                f"You requested {int(days)} day(s) of {lt} leave but only {available} are available."))
        elif lt == "casual" and enforce_casual_cap and days > casual_cap_days:
            v.append(Violation(
                CASUAL_CAP_EXCEEDED, "days",
                f"Casual leave is capped at {casual_cap_days} consecutive working days per request "
                "(HR-POL-001 §4.3); please use annual leave for longer absences."))

    if req.start_date is not None and req.start_date < today:
        v.append(Violation(
            START_DATE_PAST, "start_date",
            f"The start date {req.start_date.isoformat()} is in the past. Retroactive leave must be emailed "
            "to hrops@company.internal with manager approval within 7 days."))

    if duplicate:
        v.append(Violation(
            DUPLICATE_REQUEST, "start_date",
            f"A {lt} leave request for {req.employee_id} starting {req.start_date.isoformat()} already exists."))

    status = None
    if req.complete and not v:
        sick_long = lt == "sick" and days > SICK_MEDICAL_THRESHOLD_DAYS
        status = STATUS_PENDING_MEDICAL if sick_long else STATUS_SUBMITTED
    return ValidationResult(tuple(v), status)
