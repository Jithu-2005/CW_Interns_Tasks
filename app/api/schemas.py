"""Pydantic API request and response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class SessionCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    employee_id: str = Field(min_length=1, max_length=32)


class SessionCreateResponse(BaseModel):
    session_id: UUID
    employee_id: str
    thread_id: str
    is_active: bool
    created_at: datetime


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=2000)


class CitationResponse(BaseModel):
    label: str
    document_title: str
    document_id: str
    section_path: str
    source_file: str
    chunk_id: str


class PendingAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["leave_confirmation"]
    draft_id: str
    draft_version: int
    leave_type: str
    start_date: str
    days: int
    status: str
    allowed_actions: list[Literal["confirm", "modify", "cancel"]]


class ChatResponse(BaseModel):
    session_id: UUID
    status: Literal[
        "completed",
        "awaiting_user_input",
        "cancelled",
        "unavailable",
        "generation_unavailable",
        "validation_failed",
    ]
    assistant_message: str
    intent_results: list[dict[str, object]] = Field(default_factory=list)
    citations: list[CitationResponse] = Field(default_factory=list)
    pending_action: PendingAction | None = None
