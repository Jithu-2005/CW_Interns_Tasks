"""Deterministic leave draft validation tests."""

from datetime import date, timedelta
from zoneinfo import ZoneInfo
from uuid import uuid4

from app.services.leave_service import LeaveDraft, leave_status_for, validate_leave_draft


def _draft(*, leave_type: str | None = "sick", days: int | None = 3, start: date | None = None) -> LeaveDraft:
    if start is None:
        start = date.today() + timedelta(days=1)
    return LeaveDraft(
        draft_id=uuid4(),
        employee_id="E101",
        leave_type=leave_type,
        start_date=start,
        days=days,
    )


def test_positive_sick_days_over_two_get_medical_review_status():
    draft = _draft(days=3)
    result = validate_leave_draft(draft, available_balance=8)
    assert result.valid
    assert result.status == "PENDING_MEDICAL_DOC_REVIEW"


def test_two_sick_days_are_submitted():
    draft = _draft(days=2)
    result = validate_leave_draft(draft, available_balance=8)
    assert result.valid
    assert result.status == "SUBMITTED"


def test_insufficient_balance_is_rejected():
    result = validate_leave_draft(_draft(days=50, leave_type="casual"), available_balance=4)
    assert not result.valid
    assert any("exceed" in error for error in result.errors)


def test_casual_leave_over_three_days_is_rejected():
    result = validate_leave_draft(_draft(days=4, leave_type="casual"), available_balance=4)
    assert not result.valid
    assert any("capped" in error for error in result.errors)


def test_past_start_date_is_rejected_in_kolkata_timezone():
    today = __import__("datetime").datetime.now(tz=ZoneInfo("Asia/Kolkata")).date()
    result = validate_leave_draft(_draft(start=today - timedelta(days=1)), available_balance=8)
    assert not result.valid
    assert any("past" in error for error in result.errors)


def test_missing_fields_are_reported_separately():
    draft = LeaveDraft(uuid4(), "E101", None, None, None)
    result = validate_leave_draft(draft, available_balance=8)
    assert not result.valid
    assert set(result.missing_fields) == {"leave_type", "start_date", "days"}


def test_leave_status_helper_only_treats_sick_over_two_as_pending():
    assert leave_status_for(_draft(days=3, leave_type="sick")) == "PENDING_MEDICAL_DOC_REVIEW"
    assert leave_status_for(_draft(days=3, leave_type="annual")) == "SUBMITTED"
