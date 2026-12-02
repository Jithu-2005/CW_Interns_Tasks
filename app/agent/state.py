'''Per-session conversation state (kept strictly separate for every session_id).'''

from __future__ import annotations
from dataclasses import (asdict, dataclass, field)
from typing import Any
IDLE = 'IDLE'
AWAITING_CONFIRMATION = 'AWAITING_CONFIRMATION'
DRAFT_FIELDS = ('leave_type', 'start_date', 'days')
REQUIRED_ORDER = ('employee_id', 'leave_type', 'start_date', 'days')

@dataclass
class SessionState:
    session_id: 'str'
    employee_id: 'str | None' = None
    draft: 'dict[str, Any]' = field(default_factory=(lambda: {f: None for f in DRAFT_FIELDS}))
    stage: 'str' = IDLE
    fingerprint: 'str | None' = None
    awaiting_field: 'str | None' = None
    deferred: 'list[str]' = field(default_factory=list)
    def has_draft(self) -> bool:
        return any((v is not None for v in self.draft.values()))

    def clear_draft(self) -> None:
        self.draft = {f: None for f in DRAFT_FIELDS}
        self.stage = IDLE
        self.fingerprint = None
        self.awaiting_field = None

    def missing(self) -> list[str]:
        values = {'employee_id': self.employee_id, **self.draft}
        return [f for f in REQUIRED_ORDER if values[f] is None]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'SessionState':
        base = cls(session_id=data['session_id'])
        for k, v in data.items():
            if hasattr(base, k):
                setattr(base, k, v)
        for f in DRAFT_FIELDS:
            base.draft.setdefault(f, None)
        return base


