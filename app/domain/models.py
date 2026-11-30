"""Domain value objects shared by rules, the leave service and storage (no I/O here)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional

SUPPORTED_LEAVE_TYPES = ("annual", "sick", "casual")
STATUS_SUBMITTED = "SUBMITTED"
STATUS_PENDING_MEDICAL = "PENDING_MEDICAL_DOC_REVIEW"
ACTIVE_STATUSES = (STATUS_SUBMITTED, STATUS_PENDING_MEDICAL)  
SICK_MEDICAL_THRESHOLD_DAYS = 2  


@dataclass(frozen=True)
class LeaveInput:
    """A (possibly partial) leave request. Rules only run on the fields that are present."""

    employee_id: Optional[str] = None
    leave_type: Optional[str] = None
    start_date: Optional[date] = None
    days: Optional[float] = None  

    @property
    def complete(self) -> bool:
        """True when all four required fields are present."""
        return None not in (self.employee_id, self.leave_type, self.start_date, self.days)


@dataclass(frozen=True)
class LeaveRecord:
    """A stored leave request."""

    request_id: str
    employee_id: str
    leave_type: str
    start_date: date
    days: int
    status: str
    created_at: str

    def to_dict(self) -> dict:
        """Serialise for the API."""
        return {
            "request_id": self.request_id,
            "employee_id": self.employee_id,
            "leave_type": self.leave_type,
            "start_date": self.start_date.isoformat(),
            "days": self.days,
            "status": self.status,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class BalanceInfo:
    """Allotted and used days for one leave type."""

    allotted: int
    in_requests: int  

    @property
    def available(self) -> int:
        """Days still free to request (never negative)."""
        return max(self.allotted - self.in_requests, 0)
