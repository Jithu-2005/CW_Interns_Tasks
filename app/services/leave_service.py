"""Deterministic leave validation and atomic submission service."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from zoneinfo import ZoneInfo
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.database.models import (
    EmployeeLeaveBalance,
    LeaveBalanceReservation,
    LeaveRequest,
)


SUPPORTED_LEAVE_TYPES = frozenset({"annual", "sick", "casual"})
ZONE = ZoneInfo("Asia/Kolkata")


@dataclass(frozen=True, slots=True)
class LeaveDraft:
    draft_id: UUID
    employee_id: str
    leave_type: str | None
    start_date: date | None
    days: int | None
    draft_version: int = 1

    def to_dict(self) -> dict[str, object]:
        return {
            "draft_id": str(self.draft_id),
            "employee_id": self.employee_id,
            "leave_type": self.leave_type,
            "start_date": self.start_date.isoformat() if self.start_date else None,
            "days": self.days,
            "draft_version": self.draft_version,
        }


@dataclass(frozen=True, slots=True)
class LeaveValidation:
    valid: bool
    status: str | None
    errors: tuple[str, ...]
    missing_fields: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SubmissionResult:
    request_id: UUID
    request_code: str
    draft_id: UUID
    draft_version: int
    status: str
    already_committed: bool


class DuplicateLeaveError(LookupError):
    pass


class InsufficientLeaveBalanceError(ValueError):
    pass


def leave_status_for(draft: LeaveDraft) -> str:
    if draft.leave_type == "sick" and draft.days is not None and draft.days > 2:
        return "PENDING_MEDICAL_DOC_REVIEW"
    return "SUBMITTED"


def validate_leave_draft(
    draft: LeaveDraft,
    available_balance: int,
) -> LeaveValidation:
    missing: list[str] = []
    errors: list[str] = []
    if draft.leave_type is None:
        missing.append("leave_type")
    elif draft.leave_type not in SUPPORTED_LEAVE_TYPES:
        errors.append("Only annual, sick, and casual leave are supported.")
    if draft.start_date is None:
        missing.append("start_date")
    else:
        today = datetime.now(tz=ZONE).date()
        if draft.start_date < today:
            errors.append("Start date cannot be in the past.")
    if draft.days is None:
        missing.append("days")
    elif isinstance(draft.days, bool) or draft.days < 1:
        errors.append("Requested days must be a positive whole number.")
    elif draft.leave_type == "casual" and draft.days > 3:
        errors.append("Casual leave is capped at 3 days per request.")

    if (
        draft.days is not None
        and not isinstance(draft.days, bool)
        and draft.days >= 1
        and draft.leave_type in SUPPORTED_LEAVE_TYPES
        and draft.days > available_balance
    ):
        errors.append(
            f"Requested days exceed available {draft.leave_type} balance "
            f"({available_balance})."
        )

    if missing:
        return LeaveValidation(False, None, tuple(errors), tuple(missing))
    if errors:
        return LeaveValidation(False, None, tuple(errors), ())
    return LeaveValidation(
        True,
        leave_status_for(draft),
        (),
        (),
    )


class LeaveService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def submit_confirmed_draft(self, draft: LeaveDraft) -> SubmissionResult:
        draft_id = draft.draft_id
        draft_version = draft.draft_version
        idempotency_key = f"{draft_id}:{draft_version}"

        existing = (
            await self.session.execute(
                select(LeaveRequest)
                .where(LeaveRequest.draft_id == draft_id)
                .options(selectinload(LeaveRequest.reservation))
            )
        ).scalar_one_or_none()
        if existing is not None:
            if existing.draft_version == draft_version:
                return SubmissionResult(
                    request_id=existing.request_id,
                    request_code=existing.request_code,
                    draft_id=draft_id,
                    draft_version=draft_version,
                    status=existing.status,
                    already_committed=True,
                )
            raise DuplicateLeaveError("Draft ID belongs to a different confirmed version.")

        balance = (
            await self.session.execute(
                select(EmployeeLeaveBalance)
                .where(
                    EmployeeLeaveBalance.employee_id == draft.employee_id,
                    EmployeeLeaveBalance.leave_type == draft.leave_type,
                )
                .with_for_update()
            )
        ).scalar_one_or_none()
        if balance is None:
            raise InsufficientLeaveBalanceError("No balance exists for this leave type.")
        if draft.days is None or draft.days < 1:
            raise ValueError("Draft days must be a positive whole number.")
        if draft.days > balance.available_days:
            raise InsufficientLeaveBalanceError("Requested days exceed available balance.")

        duplicate = (
            await self.session.execute(
                select(LeaveRequest.request_id).where(
                    LeaveRequest.employee_id == draft.employee_id,
                    LeaveRequest.leave_type == draft.leave_type,
                    LeaveRequest.start_date == draft.start_date,
                )
            )
        ).first()
        if duplicate is not None:
            raise DuplicateLeaveError(
                "A leave request already exists for this employee, leave type, and start date."
            )

        status = leave_status_for(draft)
        request = LeaveRequest(
            request_id=uuid4(),
            request_code=f"LR-{uuid4().hex[:10].upper()}",
            draft_id=draft_id,
            employee_id=draft.employee_id,
            leave_type=draft.leave_type,
            start_date=draft.start_date,
            days=draft.days,
            status=status,
            draft_version=draft_version,
            idempotency_key=idempotency_key,
        )
        reservation = LeaveBalanceReservation(
            reservation_id=uuid4(),
            request_id=request.request_id,
            employee_id=draft.employee_id,
            leave_type=draft.leave_type,
            reserved_days=draft.days,
            status="ACTIVE",
        )
        balance.available_days -= draft.days
        balance.reserved_days += draft.days
        balance.updated_at = datetime.now(tz=ZONE)

        self.session.add(request)
        await self.session.flush()
        reservation.request_id = request.request_id
        self.session.add(reservation)
        try:
            await self.session.commit()
            await self.session.refresh(request)
        except Exception:
            await self.session.rollback()
            raise
        return SubmissionResult(
            request_id=request.request_id,
            request_code=request.request_code,
            draft_id=draft_id,
            draft_version=draft_version,
            status=status,
            already_committed=False,
        )
