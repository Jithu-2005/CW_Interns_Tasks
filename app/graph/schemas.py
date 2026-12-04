"""Provider-neutral intent and graph result schemas."""

from __future__ import annotations

from enum import Enum
from typing import Literal
from datetime import date

from pydantic import BaseModel, ConfigDict, Field


class IntentType(str, Enum):
    GREETING = "GREETING"
    POLICY_QUESTION = "POLICY_QUESTION"
    CHECK_LEAVE_BALANCE = "CHECK_LEAVE_BALANCE"
    CHECK_LEAVE_STATUS = "CHECK_LEAVE_STATUS"
    APPLY_LEAVE = "APPLY_LEAVE"
    CONFIRM_PENDING_LEAVE = "CONFIRM_PENDING_LEAVE"
    MODIFY_PENDING_LEAVE = "MODIFY_PENDING_LEAVE"
    CANCEL_PENDING_LEAVE = "CANCEL_PENDING_LEAVE"
    FOLLOW_UP = "FOLLOW_UP"
    UNSUPPORTED_ACTION = "UNSUPPORTED_ACTION"


class Intent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intent_id: str = Field(min_length=1)
    sequence: int = Field(ge=1)
    intent_type: IntentType
    text: str = Field(min_length=1)


class IntentList(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intents: list[Intent]


class LeaveSlotExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    leave_type: Literal["annual", "sick", "casual"] | None = None
    start_date: date | None = None
    days: int | None = Field(default=None, ge=1)


class IntentResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intent_id: str
    sequence: int
    status: Literal[
        "completed",
        "unavailable",
        "generation_unavailable",
        "error",
        "validation_failed",
        "unsupported",
    ]
    assistant_message: str
    citations: list[dict[str, object]] = Field(default_factory=list)
