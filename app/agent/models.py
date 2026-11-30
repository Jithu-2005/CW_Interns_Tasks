"""Agent-side data structures (plain dataclasses; (de)serialisable for session persistence)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Optional

from app.domain.models import LeaveInput, LeaveRecord

INTENT_TYPES = {
    "policy_question", "check_balance", "apply_leave", "leave_status",
    "confirm", "cancel_draft", "unsupported", "greeting",
}


@dataclass
class Intent:
    """One thing the user asked for, with the raw values they stated."""

    type: str
    question: Optional[str] = None          
    leave_type: Optional[str] = None        
    start_date_text: Optional[str] = None   
    days: Any = None                        
    request_id: Optional[str] = None        
    text: Optional[str] = None              


@dataclass
class Plan:
    """All intents found in one message, plus any employee ID or name stated."""

    intents: list[Intent] = field(default_factory=list)
    employee_id: Optional[str] = None
    employee_name: Optional[str] = None

    @classmethod
    def from_llm(cls, data: dict) -> "Plan":
        """Tolerant parse: unknown intent types / malformed entries are dropped, never trusted."""
        intents: list[Intent] = []
        for raw in data.get("intents") or []:
            if not isinstance(raw, dict) or raw.get("type") not in INTENT_TYPES:
                continue
            str_or_none = lambda v: (v.replace("\x00", "").strip() or None) if isinstance(v, str) else None
            intents.append(Intent(
                type=raw["type"], question=str_or_none(raw.get("question")),
                leave_type=str_or_none(raw.get("leave_type")),
                start_date_text=str_or_none(raw.get("start_date_text")),
                days=raw.get("days"), request_id=str_or_none(raw.get("request_id")),
                text=str_or_none(raw.get("text")),
            ))
        str_id = data.get("employee_id")
        emp = str_id.replace("\x00", "").strip().upper() if isinstance(str_id, str) else ""
        raw_name = data.get("employee_name")
        emp_name = raw_name.replace("\x00", "").strip() if isinstance(raw_name, str) else ""
        return cls(intents, emp or None, emp_name or None)


@dataclass
class DraftLeave:
    """A leave request being collected; nothing here is stored as a leave record."""

    leave_type: Optional[str] = None
    start_date: Optional[date] = None
    days: Optional[float] = None
    awaiting_confirmation: bool = False
    fingerprint: Optional[str] = None  

    def to_input(self, employee_id: Optional[str]) -> LeaveInput:
        """Combine the draft with the session's employee ID."""
        return LeaveInput(employee_id, self.leave_type, self.start_date, self.days)

    def missing(self, employee_id: Optional[str]) -> list[str]:
        """Names of the required fields that are still empty."""
        have = {"employee_id": employee_id, "leave_type": self.leave_type,
                "start_date": self.start_date, "days": self.days}
        return [k for k, v in have.items() if v is None]

    def is_empty(self) -> bool:
        """True when no leave detail has been collected."""
        return self.leave_type is None and self.start_date is None and self.days is None

    def invalidate_confirmation(self) -> None:
        """Forget any earlier summary so the user must confirm again."""
        self.awaiting_confirmation, self.fingerprint = False, None

    def to_dict(self) -> dict:
        """Serialise to JSON-safe values."""
        return {"leave_type": self.leave_type, "start_date": self.start_date.isoformat() if self.start_date else None,
                "days": self.days, "awaiting_confirmation": self.awaiting_confirmation, "fingerprint": self.fingerprint}

    @classmethod
    def from_dict(cls, d: dict) -> "DraftLeave":
        """Rebuild a draft saved by `to_dict`."""
        return cls(d.get("leave_type"), date.fromisoformat(d["start_date"]) if d.get("start_date") else None,
                   d.get("days"), bool(d.get("awaiting_confirmation")), d.get("fingerprint"))


def fingerprint(req: LeaveInput, status: Optional[str]) -> str:
    """Short SHA-256 of the exact request details and status shown to the user."""
    raw = f"{req.employee_id}|{req.leave_type}|{req.start_date}|{req.days}|{status}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


@dataclass
class SessionState:
    """Everything remembered about one conversation."""

    session_id: str
    employee_id: Optional[str] = None
    draft: Optional[DraftLeave] = None
    last_request_id: Optional[str] = None

    def to_dict(self) -> dict:
        """Serialise to JSON-safe values."""
        return {"session_id": self.session_id, "employee_id": self.employee_id,
                "draft": self.draft.to_dict() if self.draft else None, "last_request_id": self.last_request_id}

    @classmethod
    def from_dict(cls, d: dict) -> "SessionState":
        """Rebuild a state saved by `to_dict`."""
        return cls(d["session_id"], d.get("employee_id"),
                   DraftLeave.from_dict(d["draft"]) if d.get("draft") else None, d.get("last_request_id"))

    @property
    def draft_status(self) -> Optional[str]:
        """'COLLECTING', 'AWAITING_CONFIRMATION' or None."""
        if not self.draft:
            return None
        return "AWAITING_CONFIRMATION" if self.draft.awaiting_confirmation else "COLLECTING"


@dataclass
class TurnResult:
    """Outcome of one chat turn."""

    session_id: str
    reply: str
    intents: list[str]
    draft_status: Optional[str]
    record: Optional[LeaveRecord] = None
