"""Typed LangGraph state and reducers."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from app.graph.schemas import Intent, IntentResult


def merge_intent_results(
    current: dict[str, IntentResult],
    incoming: dict[str, IntentResult],
) -> dict[str, IntentResult]:
    if not incoming:
        return {}
    merged = dict(current)
    merged.update(incoming)
    return merged


def merge_errors(current: tuple[str, ...], incoming: tuple[str, ...]) -> tuple[str, ...]:
    if not incoming:
        return ()
    return (*current, *incoming)[-20:]


class GraphState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    current_user_message: str
    current_turn_id: str
    detected_intents: list[Intent]
    intent_results: Annotated[dict[str, IntentResult], merge_intent_results]
    errors: Annotated[tuple[str, ...], merge_errors]
    final_response: str
    pending_leave: dict[str, object]
    missing_fields: tuple[str, ...]
    validation_result: dict[str, object]
    confirmation_state: dict[str, object]
    submission_result: dict[str, object]
