"""Pydantic models for the HTTP boundary only (the core uses plain dataclasses)."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Body of POST /chat."""

    message: str = Field(min_length=1, max_length=2000)
    session_id: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")


class ChatResponse(BaseModel):
    """Response of POST /chat."""

    session_id: str
    reply: str
    intents: list[str]
    draft_status: Optional[str] = None  # COLLECTING | AWAITING_CONFIRMATION | null
    request_id: Optional[str] = None    # set when a leave record was created this turn


class LeaveRequestOut(BaseModel):
    """One stored leave request."""

    request_id: str
    employee_id: str
    leave_type: str
    start_date: str
    days: int
    status: str
    created_at: str


class MessageOut(BaseModel):
    """One chat history message."""

    role: str          # "user" | "assistant"
    content: str
    created_at: str


class HistoryOut(BaseModel):
    """Conversation history of a session."""

    session_id: str
    messages: list[MessageOut]


class SessionSummaryOut(BaseModel):
    """Summary of one saved conversation for the session switcher."""

    session_id: str
    employee_id: Optional[str] = None
    draft_status: Optional[str] = None
    preview: str
    updated_at: str


class SessionListOut(BaseModel):
    """Recent saved conversations."""

    sessions: list[SessionSummaryOut]
