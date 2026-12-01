"""Leave draft collection, confirmation, and read-only validation nodes."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

from langgraph.types import interrupt
from sqlalchemy import select

from app.database.models import EmployeeLeaveBalance
from app.graph.schemas import IntentResult, IntentType
from app.graph.state import GraphState
from app.services.leave_service import (
    DuplicateLeaveError,
    InsufficientLeaveBalanceError,
    LeaveDraft,
    LeaveService,
    validate_leave_draft,
)

ZONE = ZoneInfo("Asia/Kolkata")


def _parse_date(text: str) -> date | None:
    match = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", text)
    if match:
        try:
            return date.fromisoformat(match.group(1))
        except ValueError:
            return None
    if "next monday" in text.lower():
        today = datetime.now(tz=ZONE).date()
        days_ahead = (7 - today.weekday()) % 7
        if days_ahead == 0:
            days_ahead = 7
        return today + timedelta(days=days_ahead)
    return None


def _parse_fields(text: str) -> dict[str, object]:
    lower = text.lower()
    fields: dict[str, object] = {}
    if "annual" in lower:
        fields["leave_type"] = "annual"
    elif "sick" in lower:
        fields["leave_type"] = "sick"
    elif "casual" in lower:
        fields["leave_type"] = "casual"

    decimal_match = re.search(r"\b(\d+\.\d+)\s*(?:days?|d)\b", lower)
    if decimal_match:
        fields["days"] = -1
    else:
        whole_match = re.search(r"\b(\d+)\s*(?:days?|d)\b", lower)
        if whole_match:
            fields["days"] = int(whole_match.group(1))
        else:
            bare_match = re.search(r"\b(?:make it|change to|to)\s+(\d+)\b", lower)
            if bare_match:
                fields["days"] = int(bare_match.group(1))

    parsed = _parse_date(text)
    if parsed:
        fields["start_date"] = parsed
    return fields


def _draft_from_state(payload: dict[str, object], employee_id: str) -> LeaveDraft:
    raw = payload.get("pending_leave") or {}
    raw_id = raw.get("draft_id")
    draft_id = UUID(str(raw_id)) if raw_id else uuid4()
    raw_start = raw.get("start_date")
    start_date = date.fromisoformat(str(raw_start)) if raw_start else None
    raw_type = raw.get("leave_type")
    raw_days = raw.get("days")
    return LeaveDraft(
        draft_id=draft_id,
        employee_id=employee_id,
        leave_type=str(raw_type) if raw_type else None,
        start_date=start_date,
        days=int(raw_days) if isinstance(raw_days, (int, float)) and not isinstance(raw_days, bool) else None,
        draft_version=int(raw.get("draft_version", 1)),
    )


def _merge(draft: LeaveDraft, fields: dict[str, object]) -> LeaveDraft:
    leave_type = fields.get("leave_type", draft.leave_type)
    start_date = fields.get("start_date", draft.start_date)
    days = fields["days"] if "days" in fields else draft.days
    return LeaveDraft(
        draft_id=draft.draft_id,
        employee_id=draft.employee_id,
        leave_type=str(leave_type) if leave_type else None,
        start_date=start_date if isinstance(start_date, date) else draft.start_date,
        days=int(days) if isinstance(days, (int, float)) and not isinstance(days, bool) else draft.days,
        draft_version=draft.draft_version,
    )


async def _available_balance(context, draft: LeaveDraft) -> int:
    if draft.leave_type not in {"annual", "sick", "casual"}:
        return 0
    async with context.database.session() as session:
        balance = (
            await session.execute(
                select(EmployeeLeaveBalance).where(
                    EmployeeLeaveBalance.employee_id == draft.employee_id,
                    EmployeeLeaveBalance.leave_type == draft.leave_type,
                )
            )
        ).scalar_one_or_none()
    return balance.available_days if balance is not None else 0


async def prepare_leave_request(payload: dict[str, object], runtime) -> dict[str, object]:
    context = runtime.context
    message = str(payload.get("current_user_message", ""))
    lower = message.lower().strip()
    confirmation = payload.get("confirmation_state") or {}

    draft = _draft_from_state(payload, context.employee_id)
    if confirmation.get("status") == "needs_revalidation":
        return await _build_validation(draft, context)
    if confirmation.get("status") == "awaiting_confirmation":
        if lower.startswith(("cancel", "stop", "discard")):
            return {
                "pending_leave": {},
                "confirmation_state": {"status": "cancelled", "draft_version": 0},
                "submission_result": {},
                "intent_results": {
                    "leave-draft": IntentResult(
                        intent_id="leave-draft",
                        sequence=1,
                        status="completed",
                        assistant_message="Leave application cancelled. No leave record was created.",
                    )
                },
            }
        if lower.startswith(("confirm", "yes")):
            return {
                "confirmation_state": {
                    "status": "awaiting_confirmation",
                    "draft_version": draft.draft_version,
                }
            }
        if lower.startswith(("modify", "actually", "make", "change")):
            fields = _parse_fields(message)
            extractor = getattr(context.classifier, "extract_leave_slots", None)
            if extractor is not None:
                try:
                    slots = extractor(message)
                    if slots.leave_type is not None:
                        fields["leave_type"] = slots.leave_type
                    if slots.start_date is not None:
                        fields["start_date"] = slots.start_date
                    if slots.days is not None:
                        fields["days"] = slots.days
                except Exception:
                    pass
            modified = _merge(draft, fields)
            modified = LeaveDraft(
                draft_id=modified.draft_id,
                employee_id=modified.employee_id,
                leave_type=modified.leave_type,
                start_date=modified.start_date,
                days=modified.days,
                draft_version=modified.draft_version + 1,
            )
            return await _build_validation(modified, context)
        return {
            "confirmation_state": {
                "status": "awaiting_confirmation",
                "draft_version": draft.draft_version,
            }
        }

    fields = _parse_fields(message)
    draft = _merge(draft, fields)
    if payload.get("pending_leave"):
        draft = LeaveDraft(
            draft_id=draft.draft_id,
            employee_id=draft.employee_id,
            leave_type=draft.leave_type,
            start_date=draft.start_date,
            days=draft.days,
            draft_version=draft.draft_version,
        )
    return await _build_validation(draft, context)


async def _build_validation(draft: LeaveDraft, context) -> dict[str, object]:
    available = await _available_balance(context, draft)
    validation = validate_leave_draft(draft, available)
    base: dict[str, object] = {
        "pending_leave": draft.to_dict(),
        "missing_fields": validation.missing_fields,
        "validation_result": {
            "valid": validation.valid,
            "status": validation.status,
            "errors": list(validation.errors),
            "missing_fields": list(validation.missing_fields),
        },
    }
    if not validation.valid:
        base["confirmation_state"] = {
            "status": "none",
            "draft_version": draft.draft_version,
        }
        parts = list(validation.errors)
        if validation.missing_fields:
            parts.append("Missing required fields: " + ", ".join(validation.missing_fields) + ".")
        base["intent_results"] = {
            "leave-draft": IntentResult(
                intent_id="leave-draft",
                sequence=1,
                status="validation_failed",
                assistant_message=" ".join(parts) or "Please provide the missing leave details.",
            )
        }
        return base

    base["confirmation_state"] = {
        "status": "awaiting_confirmation",
        "draft_version": draft.draft_version,
    }
    base["intent_results"] = {
        "leave-draft": IntentResult(
            intent_id="leave-draft",
            sequence=1,
            status="completed",
            assistant_message=(
                f"Please confirm {draft.leave_type} leave from "
                f"{draft.start_date.isoformat()} for {draft.days} day(s), "
                f"status {validation.status}, employee {draft.employee_id}. "
                "Reply confirm, modify, or cancel."
            ),
        )
    }
    return base


async def await_confirmation(state: GraphState, runtime) -> dict[str, object]:
    confirmation = state.get("confirmation_state") or {}
    if confirmation.get("status") != "awaiting_confirmation":
        return {}

    resume = interrupt(
        {
            "draft": state.get("pending_leave"),
            "status": (state.get("validation_result") or {}).get("status"),
            "confirmation_required": True,
            "message": "Reply confirm, modify, or cancel.",
        }
    )
    action = str(resume).lower().strip()
    if action in {"cancel", "stop", "discard"}:
        return {
            "pending_leave": {},
            "confirmation_state": {"status": "cancelled", "draft_version": 0},
            "submission_result": {},
            "intent_results": {
                "leave-draft": IntentResult(
                    intent_id="leave-draft",
                    sequence=1,
                    status="completed",
                    assistant_message="Leave application cancelled. No leave record was created.",
                )
            },
        }
    if action not in {"confirm", "yes", "confirmed"}:
        lower_action = action.lower()
        from app.graph.classifier import DeterministicIntentClassifier

        classified = DeterministicIntentClassifier().classify(action)
        if any(intent.intent_type == IntentType.APPLY_LEAVE for intent in classified.intents):
            fields = _parse_fields(action)
            extractor = getattr(runtime.context.classifier, "extract_leave_slots", None)
            if extractor is not None:
                try:
                    slots = extractor(action)
                    if slots.leave_type is not None:
                        fields["leave_type"] = slots.leave_type
                    if slots.start_date is not None:
                        fields["start_date"] = slots.start_date
                    if slots.days is not None:
                        fields["days"] = slots.days
                except Exception:
                    pass
            draft = _merge(
                LeaveDraft(
                    draft_id=uuid4(),
                    employee_id=runtime.context.employee_id,
                    leave_type=None,
                    start_date=None,
                    days=None,
                    draft_version=1,
                ),
                fields,
            )
            result = await _build_validation(draft, runtime.context)
            validation = result["validation_result"]
            if validation["errors"]:
                result["pending_leave"] = {}
            return result
        if lower_action.startswith(("modify", "actually", "make", "change")):
            draft = _draft_from_state(state, runtime.context.employee_id)
            fields = _parse_fields(action)
            extractor = getattr(runtime.context.classifier, "extract_leave_slots", None)
            if extractor is not None:
                try:
                    slots = extractor(action)
                    if slots.leave_type is not None:
                        fields["leave_type"] = slots.leave_type
                    if slots.start_date is not None:
                        fields["start_date"] = slots.start_date
                    if slots.days is not None:
                        fields["days"] = slots.days
                except Exception:
                    pass
            modified = _merge(draft, fields)
            modified = LeaveDraft(
                draft_id=modified.draft_id,
                employee_id=modified.employee_id,
                leave_type=modified.leave_type,
                start_date=modified.start_date,
                days=modified.days,
                draft_version=modified.draft_version + 1,
            )
            validation = validate_leave_draft(
                modified,
                await _available_balance(runtime.context, modified),
            )
            base = {
                "pending_leave": modified.to_dict(),
                "missing_fields": validation.missing_fields,
                "validation_result": {
                    "valid": validation.valid,
                    "status": validation.status,
                    "errors": list(validation.errors),
                    "missing_fields": list(validation.missing_fields),
                },
                "confirmation_state": {
                    "status": "needs_revalidation",
                    "draft_version": modified.draft_version,
                },
            }
            return base
        return {
            "intent_results": {
                "leave-draft": IntentResult(
                    intent_id="leave-draft",
                    sequence=1,
                    status="completed",
                    assistant_message="Reply confirm, modify, or cancel.",
                )
            }
        }

    draft = _draft_from_state(state, runtime.context.employee_id)
    available = await _available_balance(runtime.context, draft)
    validation = validate_leave_draft(draft, available)
    if not validation.valid:
        return {
            "confirmation_state": {"status": "invalidated", "draft_version": draft.draft_version},
            "intent_results": {
                "leave-draft": IntentResult(
                    intent_id="leave-draft",
                    sequence=1,
                    status="error",
                    assistant_message="The leave draft failed validation: "
                    + " ".join(validation.errors or validation.missing_fields),
                )
            },
        }
    try:
        async with runtime.context.database.session() as session:
            result = await LeaveService(session).submit_confirmed_draft(draft)
    except (DuplicateLeaveError, InsufficientLeaveBalanceError, ValueError) as exc:
        return {
            "confirmation_state": {"status": "invalidated", "draft_version": draft.draft_version},
            "submission_result": {},
            "intent_results": {
                "leave-draft": IntentResult(
                    intent_id="leave-draft",
                    sequence=1,
                    status="error",
                    assistant_message=str(exc),
                )
            },
        }

    return {
        "pending_leave": {},
        "confirmation_state": {"status": "submitted", "draft_version": draft.draft_version},
        "submission_result": {
            "request_id": str(result.request_id),
            "request_code": result.request_code,
            "status": result.status,
            "draft_id": str(result.draft_id),
            "draft_version": result.draft_version,
        },
        "intent_results": {
            "leave-draft": IntentResult(
                intent_id="leave-draft",
                sequence=1,
                status="completed",
                assistant_message=(
                    f"Leave request {result.request_code} was "
                    f"{'retrieved as an existing committed request' if result.already_committed else 'submitted'} "
                    f"with status {result.status}."
                ),
            )
        },
    }
