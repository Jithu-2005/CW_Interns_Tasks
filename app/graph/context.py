"""Trusted runtime context for graph execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol
from uuid import UUID


class RAGProtocol(Protocol):
    def answer(self, message: str) -> dict[str, object]: ...


@dataclass(frozen=True, slots=True)
class GraphContext:
    employee_id: str
    session_id: UUID
    thread_id: str
    rag: RAGProtocol
    database: object
    classifier: object
