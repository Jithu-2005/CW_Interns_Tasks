"""The leave-request state machine.

    (no draft) --apply--> COLLECTING --all 4 fields + rules pass--> AWAITING_CONFIRMATION
         ^                    |  ^                                        |
         |   rule violation: offending field is dropped & re-asked        |
         |                    v  |                                        |
         +--cancel / confirmed--(record created)<--"confirm"--------------+
                                         any changed detail => confirmation INVALIDATED, rules re-run

A leave record is only ever written from `confirm()`, and only when the draft is
AWAITING_CONFIRMATION *and* its fingerprint matches what the user was shown.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from typing import Optional

from app.agent import formatter as fmt
from app.agent.models import DraftLeave, Intent, SessionState, fingerprint
from app.domain.employees import EmployeeDirectory
from app.domain.leave_service import LeaveRejected, LeaveService
from app.domain.models import LeaveRecord
from app.domain.parsing import coerce_days, normalize_leave_type, parse_date_text
from app.domain.rules import ValidationResult

log = logging.getLogger("agent.leave_flow")


@dataclass
class DraftUpdate:
    """Reply text and whether the message changed the draft."""

    message: str
    changed: bool  


class LeaveFlow:
    """Draft -> validate -> confirm -> submit state machine for one session's leave request."""

    def __init__(self, service: LeaveService, employees: EmployeeDirectory):
        """Keep the leave service and employee directory."""
        self.service, self.employees = service, employees

    
    def update_draft(self, state: SessionState, intent: Intent, today: date, *,
                     force_changed: bool = False, employee_already_asked: bool = False) -> DraftUpdate:
        """Merge newly stated slots into the session draft, re-validate, and decide the next prompt.

        Any real change invalidates a pending confirmation. Fields that break a rule are dropped
        and asked for again.

        Args:
            state: Session state. `state.draft` is created or updated IN PLACE.
            intent: apply_leave intent carrying raw leave_type / start_date_text / days (each may be None).
            today: Current date for date parsing and the past-date rule.
            force_changed: Treat the draft as changed even if no slot changed (e.g. employee switched).
            employee_already_asked: Suppress a second "what's your employee ID" in the same reply.

        Returns:
            DraftUpdate(message, changed). `message` is a rejection, a missing-field prompt, or
            the confirmation summary.

        Side effects:
            Mutates `state.draft`. Never writes a leave record.
        """
        draft = state.draft or DraftLeave()
        notes: list[str] = []
        changed = force_changed

        if intent.leave_type:
            new = normalize_leave_type(intent.leave_type)
            if new != draft.leave_type:
                draft.leave_type, changed = new, True
        if intent.start_date_text:
            parsed = parse_date_text(intent.start_date_text, today)
            if parsed is None:
                notes.append(f"I couldn't understand the date “{intent.start_date_text}”. "
                             "Please give it like 2026-12-07 or 'next Monday'.")
            elif parsed != draft.start_date:
                draft.start_date, changed = parsed, True
        if intent.days is not None:
            days = coerce_days(intent.days)
            if days is None:
                notes.append(f"I couldn't understand the number of days “{intent.days}”.")
            elif days != draft.days:
                draft.days, changed = days, True

        state.draft = draft
        if changed:
            draft.invalidate_confirmation()  # any modification voids a previous confirmation prompt
            log.info("session=%s draft changed -> confirmation invalidated", state.session_id)
        msg = self._advance(state, today, notes, employee_already_asked)
        return DraftUpdate(msg, changed)

    def _advance(self, state: SessionState, today: date, notes: list[str], employee_already_asked: bool) -> str:
        """Validate the draft, then return a rejection, a missing-field prompt or the summary."""
        draft = state.draft
        req = draft.to_input(state.employee_id)
        result = self.service.validate(req, today)  # runs every rule whose inputs are present
        parts = list(notes)

        if not result.ok:
            parts.append(fmt.rejection(result.violations))
            self._drop_offending_fields(draft, result)
            draft.invalidate_confirmation()
        missing = draft.missing(state.employee_id)
        if missing:
            draft.invalidate_confirmation()
            parts.append(fmt.ask_missing(missing, employee_already_asked=employee_already_asked))
        elif result.ok:
            draft.awaiting_confirmation = True
            draft.fingerprint = fingerprint(req, result.status)
            parts.append(fmt.confirmation_summary(self.employees.get(state.employee_id), req, result.status))
        return "\n\n".join(parts)

    @staticmethod
    def _drop_offending_fields(draft: DraftLeave, result: ValidationResult) -> None:
        """Clear the draft fields that broke a rule so they are asked again."""
        for v in result.violations:
            if v.field in ("leave_type", "start_date", "days"):
                setattr(draft, v.field, None)

    
    def confirm(self, state: SessionState, today: date) -> tuple[str, Optional[LeaveRecord]]:
        """Submit the pending draft. This is the only path that creates a leave record.

        The draft must be AWAITING_CONFIRMATION, must still pass the rules, and its fingerprint must
        match the summary the user saw. Otherwise nothing is written and the user is re-prompted.

        Args:
            state: Session state holding the draft.
            today: Current date.

        Returns:
            (reply_text, record). `record` is None when nothing was written.

        Side effects:
            On success, writes one `leave_requests` row via `LeaveService.submit`, clears the draft
            and sets `state.last_request_id`.
        """
        draft = state.draft
        if draft is None or not draft.awaiting_confirmation:
            return fmt.nothing_to_confirm(), None
        req = draft.to_input(state.employee_id)
        result = self.service.validate(req, today)  # re-validate at the moment of writing
        if not result.ok:
            self._drop_offending_fields(draft, result)
            draft.invalidate_confirmation()
            return fmt.rejection(result.violations), None
        if draft.fingerprint != fingerprint(req, result.status):  # details differ from what user saw
            draft.invalidate_confirmation()
            return self._advance(state, today, [], False), None
        try:
            record = self.service.submit(req, today)
        except LeaveRejected as exc:
            self._drop_offending_fields(draft, exc.result)
            draft.invalidate_confirmation()
            return fmt.rejection(exc.result.violations), None
        state.draft, state.last_request_id = None, record.request_id
        return fmt.submitted(record), record

    
    @staticmethod
    def cancel(state: SessionState) -> str:
        """Discard the pending draft (if any). Never touches stored leave records.

        Returns:
            Confirmation text, or a note that there was nothing to cancel.
        """
        if state.draft is None:
            return fmt.nothing_to_cancel()
        state.draft = None
        return fmt.cancelled()
