"""Read-only LangGraph nodes."""

from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import select

from app.database.models import EmployeeLeaveBalance, LeaveRequest
from app.graph.context import GraphContext
from app.graph.schemas import Intent, IntentResult, IntentType
from app.graph.state import GraphState

_FOLLOWUP_PHRASES = (
    "in short",
    "give me in short",
    "short",
    "shorter",
    "minimize",
    "minimise",
    "summarize",
    "summarise",
    "summary",
    "tl;dr",
    "tldr",
    "explain more",
    "more details",
    "elaborate",
    "briefly",
    "only leave policy",
    "only sick leave",
    "only annual leave",
    "only casual leave",
    "only wfh",
    "only holidays",
)


def _has_assistant_history(messages: Any) -> bool:
    return any(isinstance(msg, AIMessage) and str(msg.content).strip() for msg in (messages or []))


def _is_contextual_followup(message: str) -> bool:
    normalized = " ".join(message.lower().strip().split())
    if not normalized:
        return False
    return any(phrase in normalized for phrase in _FOLLOWUP_PHRASES) or normalized.startswith("only ")


async def reset_turn(state: GraphState, runtime: Any) -> dict[str, object]:
    return {
        "current_turn_id": state.get("current_turn_id") or "",
        "detected_intents": [],
        "intent_results": {},
        "errors": (),
        "final_response": "",
    }


async def classify_intents(state: GraphState, runtime: Any) -> dict[str, object]:
    classifier = getattr(runtime.context, "classifier", None)
    if classifier is None:
        raise RuntimeError("Intent classifier is unavailable")
    message = state["current_user_message"]
    if _has_assistant_history(state.get("messages")) and _is_contextual_followup(message):
        return {
            "detected_intents": [
                Intent(
                    intent_id="intent-1",
                    sequence=1,
                    intent_type=IntentType.FOLLOW_UP,
                    text=message,
                )
            ]
        }
    try:
        result = classifier.classify(message)
    except Exception:
        from app.graph.classifier import DeterministicIntentClassifier
        result = DeterministicIntentClassifier().classify(message)
    return {"detected_intents": result.intents}


def dispatch_intents(state: GraphState) -> list:
    from langgraph.types import Send

    sends = []
    for intent in state.get("detected_intents", []):
        if intent.intent_type == IntentType.GREETING:
            sends.append(Send("greeting", {"intent": intent}))
        elif intent.intent_type == IntentType.POLICY_QUESTION:
            sends.append(Send("policy_qa", {"intent": intent}))
        elif intent.intent_type == IntentType.FOLLOW_UP:
            sends.append(Send("follow_up", {"intent": intent, "messages": state.get("messages", [])}))
        elif intent.intent_type == IntentType.CHECK_LEAVE_BALANCE:
            sends.append(Send("leave_balance", {"intent": intent}))
        elif intent.intent_type == IntentType.CHECK_LEAVE_STATUS:
            sends.append(Send("leave_status", {"intent": intent}))
        elif intent.intent_type in {
            IntentType.APPLY_LEAVE,
            IntentType.CONFIRM_PENDING_LEAVE,
            IntentType.MODIFY_PENDING_LEAVE,
            IntentType.CANCEL_PENDING_LEAVE,
        }:
            sends.append(Send(
                "leave_workflow",
                {
                    "intent": intent,
                    "current_user_message": state.get("current_user_message", ""),
                    "pending_leave": state.get("pending_leave", {}),
                    "confirmation_state": state.get("confirmation_state", {}),
                    "validation_result": state.get("validation_result", {}),
                    "missing_fields": state.get("missing_fields", ()),
                },
            ))
        else:
            sends.append(Send("unsupported", {"intent": intent}))
    return sends


async def policy_qa(payload: dict[str, object], runtime: Any) -> dict[str, object]:
    intent = payload["intent"]
    try:
        on_token = None
        try:
            from langgraph.config import get_stream_writer

            writer = get_stream_writer()
            if writer is not None:
                on_token = lambda token: writer({"type": "token", "token": token})
        except Exception:
            on_token = None

        if on_token is not None:
            try:
                result = await asyncio.to_thread(
                    runtime.context.rag.answer, intent.text, on_token=on_token
                )
            except TypeError:
                result = await asyncio.to_thread(runtime.context.rag.answer, intent.text)
        else:
            result = await asyncio.to_thread(runtime.context.rag.answer, intent.text)
        intent_result = IntentResult(
            intent_id=intent.intent_id,
            sequence=intent.sequence,
            status=result["status"],
            assistant_message=result["assistant_message"],
            citations=result["citations"],
        )
        return {"intent_results": {intent.intent_id: intent_result}}
    except Exception:
        intent_result = IntentResult(
            intent_id=intent.intent_id,
            sequence=intent.sequence,
            status="error",
            assistant_message="Policy retrieval is temporarily unavailable.",
        )
        return {
            "intent_results": {intent.intent_id: intent_result},
            "errors": (f"{intent.intent_id}: policy retrieval failed",),
        }


async def leave_balance(payload: dict[str, object], runtime: Any) -> dict[str, object]:
    intent = payload["intent"]
    context: GraphContext = runtime.context
    try:
        async with context.database.session() as session:
            rows = (
                await session.execute(
                    select(EmployeeLeaveBalance).where(
                        EmployeeLeaveBalance.employee_id == context.employee_id
                    )
                )
            ).scalars().all()
        balances = {
            row.leave_type: {
                "available": row.available_days,
                "reserved": row.reserved_days,
                "used": row.used_days,
            }
            for row in rows
        }
        message = "Leave balances: " + ", ".join(
            f"{leave_type}={values['available']}"
            for leave_type, values in sorted(balances.items())
        )
        if not balances:
            message = "No leave balances are available for this employee."
        result = IntentResult(
            intent_id=intent.intent_id,
            sequence=intent.sequence,
            status="completed",
            assistant_message=message,
        )
        return {"intent_results": {intent.intent_id: result}}
    except Exception:
        result = IntentResult(
            intent_id=intent.intent_id,
            sequence=intent.sequence,
            status="error",
            assistant_message="Leave balances are temporarily unavailable.",
        )
        return {
            "intent_results": {intent.intent_id: result},
            "errors": (f"{intent.intent_id}: balance read failed",),
        }


async def leave_status(payload: dict[str, object], runtime: Any) -> dict[str, object]:
    intent = payload["intent"]
    context: GraphContext = runtime.context
    try:
        async with context.database.session() as session:
            rows = (
                await session.execute(
                    select(LeaveRequest)
                    .where(LeaveRequest.employee_id == context.employee_id)
                    .order_by(LeaveRequest.created_at.desc())
                )
            ).scalars().all()
        if not rows:
            message = "No submitted leave requests were found."
        else:
            message = "; ".join(
                f"{row.request_code}: {row.status}"
                for row in rows[:5]
            )
        result = IntentResult(
            intent_id=intent.intent_id,
            sequence=intent.sequence,
            status="completed",
            assistant_message=message,
        )
        return {"intent_results": {intent.intent_id: result}}
    except Exception:
        result = IntentResult(
            intent_id=intent.intent_id,
            sequence=intent.sequence,
            status="error",
            assistant_message="Leave request status is temporarily unavailable.",
        )
        return {
            "intent_results": {intent.intent_id: result},
            "errors": (f"{intent.intent_id}: status read failed",),
        }


async def unsupported(payload: dict[str, object], runtime: Any) -> dict[str, object]:
    intent = payload["intent"]
    result = IntentResult(
        intent_id=intent.intent_id,
        sequence=intent.sequence,
        status="unsupported",
        assistant_message="This request is outside the supported HR policy and leave read scope.",
    )
    return {"intent_results": {intent.intent_id: result}}


async def greeting(payload: dict[str, object], runtime: Any) -> dict[str, object]:
    intent = payload["intent"]
    result = IntentResult(
        intent_id=intent.intent_id,
        sequence=intent.sequence,
        status="completed",
        assistant_message="Hi! I can help with HR policies, leave balances, and leave requests.",
    )
    return {"intent_results": {intent.intent_id: result}}


async def follow_up(payload: dict[str, object], runtime: Any) -> dict[str, object]:
    intent = payload["intent"]
    history = [
        msg
        for msg in (payload.get("messages") or [])[-6:]
        if isinstance(msg, (HumanMessage, AIMessage)) and str(msg.content).strip()
    ]
    last_ai = next(
        (str(msg.content) for msg in reversed(history) if isinstance(msg, AIMessage)),
        "",
    )
    if not last_ai:
        return {
            "intent_results": {
                intent.intent_id: IntentResult(
                    intent_id=intent.intent_id,
                    sequence=intent.sequence,
                    status="unavailable",
                    assistant_message="There is no previous response to refine. Please ask an HR policy or leave question.",
                )
            }
        }

    llm = getattr(getattr(runtime.context, "rag", None), "llm", None)
    if llm is None:
        return {
            "intent_results": {
                intent.intent_id: IntentResult(
                    intent_id=intent.intent_id,
                    sequence=intent.sequence,
                    status="completed",
                    assistant_message=last_ai,
                )
            }
        }

    on_token = None
    try:
        from langgraph.config import get_stream_writer

        writer = get_stream_writer()
        if writer is not None:
            on_token = lambda token: writer({"type": "token", "token": token})
    except Exception:
        on_token = None

    history_text = "\n".join(
        f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
        for m in history
    )
    system_prompt = (
        "You are a concise HR assistant. Answer the user's follow-up request using ONLY "
        "the conversation history below. If the user asks for a shorter or summarized version, "
        "be brief and use bullet points when helpful. If they ask to filter to a specific topic, "
        "include only that topic from the prior response. Preserve any citation labels like [S1] "
        "and do not invent new facts."
    )
    user_prompt = f"Conversation history:\n{history_text}\n\nFollow-up request: {intent.text}"

    def _run_llm() -> str:
        if on_token is not None and hasattr(llm, "stream_text"):
            chunks: list[str] = []
            for token in llm.stream_text(
                system=system_prompt,
                prompt=user_prompt,
                max_tokens=500,
            ):
                chunks.append(token)
                on_token(token)
            return "".join(chunks)
        return llm.complete_text(
            system=system_prompt,
            prompt=user_prompt,
            max_tokens=500,
        ).text

    try:
        answer_text = (await asyncio.to_thread(_run_llm)).strip() or last_ai
        return {
            "intent_results": {
                intent.intent_id: IntentResult(
                    intent_id=intent.intent_id,
                    sequence=intent.sequence,
                    status="completed",
                    assistant_message=answer_text,
                )
            }
        }
    except Exception:
        return {
            "intent_results": {
                intent.intent_id: IntentResult(
                    intent_id=intent.intent_id,
                    sequence=intent.sequence,
                    status="error",
                    assistant_message="Unable to refine the previous response right now.",
                )
            }
        }


async def compose_response(state: GraphState, runtime: Any) -> dict[str, object]:
    ordered = sorted(
        state.get("intent_results", {}).values(),
        key=lambda result: result.sequence,
    )
    visible = [result for result in ordered if result.status != "unsupported"]
    if not visible:
        visible = ordered
    messages = [HumanMessage(content=state["current_user_message"])]
    for result in visible:
        messages.append(AIMessage(content=result.assistant_message))
    response = "\n".join(result.assistant_message for result in visible)
    if not response:
        response = "I could not determine a supported read-only intent."
    return {"messages": messages, "final_response": response}
