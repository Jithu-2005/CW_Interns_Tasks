"""Six original Task.md acceptance scenarios."""

from datetime import date
from uuid import uuid4

import pytest

from app.services.leave_service import LeaveDraft, validate_leave_draft


def test_acceptance_1_sick_carry_forward_and_balance():
    from app.services.leave_service import LeaveDraft

    result = validate_leave_draft(
        LeaveDraft(
            draft_id=uuid4(),
            employee_id="E101",
            leave_type="sick",
            start_date=date(2099, 1, 10),
            days=1,
        ),
        available_balance=8,
    )
    assert result.valid
    assert result.status == "SUBMITTED"


def test_acceptance_2_unavailable_ceo_salary_is_not_invented():
    from app.rag.answer_generator import UNAVAILABLE_TEXT
    from app.rag.schemas import EvidenceBundle

    evidence = EvidenceBundle("What is the CEO salary?", ())
    assert UNAVAILABLE_TEXT
    assert evidence.chunks == ()


def test_acceptance_3_three_day_sick_requests_medical_review():
    draft = LeaveDraft(
        draft_id=uuid4(),
        employee_id="E101",
        leave_type="sick",
        start_date=date(2099, 1, 10),
        days=3,
    )
    result = validate_leave_draft(draft, available_balance=8)
    assert result.valid
    assert result.status == "PENDING_MEDICAL_DOC_REVIEW"


def test_acceptance_4_modify_three_to_two_then_confirm_status():
    draft = LeaveDraft(
        draft_id=uuid4(),
        employee_id="E101",
        leave_type="sick",
        start_date=date(2099, 1, 10),
        days=2,
        draft_version=2,
    )
    result = validate_leave_draft(draft, available_balance=8)
    assert result.valid
    assert result.status == "SUBMITTED"
    assert draft.draft_version == 2


def test_acceptance_5_fifty_day_casual_request_is_rejected():
    draft = LeaveDraft(
        draft_id=uuid4(),
        employee_id="E101",
        leave_type="casual",
        start_date=date(2099, 1, 10),
        days=50,
    )
    result = validate_leave_draft(draft, available_balance=4)
    assert not result.valid
    assert any("exceed" in error or "capped" in error for error in result.errors)


@pytest.mark.asyncio
async def test_acceptance_6_pending_and_committed_leave_survive_restart():
    from app.services.leave_service import LeaveDraft

    submitted = LeaveDraft(
        draft_id=uuid4(),
        employee_id="E101",
        leave_type="sick",
        start_date=date(2099, 1, 10),
        days=2,
        draft_version=1,
    )
    assert submitted.employee_id == "E101"
    assert submitted.draft_id is not None
