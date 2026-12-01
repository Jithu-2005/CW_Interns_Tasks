"""Read-only LangGraph foundation tests."""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langgraph.types import Command

from app.graph.classifier import DeterministicIntentClassifier
from app.graph.context import GraphContext
from app.graph.schemas import Intent, IntentList, IntentType
from app.graph.workflow import build_read_only_graph


class FakeRAG:
    def answer(self, message: str) -> dict[str, object]:
        return {
            "status": "generation_unavailable",
            "assistant_message": "Answer generation is unavailable.",
            "citations": [],
        }


class FakeBalanceSession:
    async def execute(self, statement):
        class Scalar:
            def __init__(self):
                self.row = SimpleNamespace(
                    leave_type="sick",
                    available_days=8,
                    reserved_days=0,
                    used_days=0,
                )
            def all(self):
                return [self.row]
            def scalar_one_or_none(self):
                return self.row
        class Result:
            def scalars(self):
                return Scalar()
            def scalar_one_or_none(self):
                return Scalar().row
        return Result()


class FakeDatabase:
    @asynccontextmanager
    async def session(self):
        yield FakeBalanceSession()


def test_deterministic_classifier_handles_policy_and_balance():
    result = DeterministicIntentClassifier().classify(
        "What is the sick policy and my leave balance?"
    )
    assert [item.intent_type for item in result.intents] == [
        IntentType.POLICY_QUESTION,
        IntentType.CHECK_LEAVE_BALANCE,
    ]


def test_deterministic_classifier_returns_unsupported_for_unknown_request():
    result = DeterministicIntentClassifier().classify("Tell me a joke")
    assert result.intents[0].intent_type == IntentType.UNSUPPORTED_ACTION


def test_deterministic_classifier_detects_leave_control_intents():
    classifier = DeterministicIntentClassifier()
    assert classifier.classify("apply for 3 days sick leave next Monday").intents[0].intent_type == IntentType.APPLY_LEAVE
    assert classifier.classify("confirm").intents[0].intent_type == IntentType.CONFIRM_PENDING_LEAVE
    assert classifier.classify("make it 2 days").intents[0].intent_type == IntentType.MODIFY_PENDING_LEAVE
    assert classifier.classify("cancel").intents[0].intent_type == IntentType.CANCEL_PENDING_LEAVE


def test_deterministic_classifier_splits_multi_policy_request():
    result = DeterministicIntentClassifier().classify(
        "Can I work from abroad, what are the December holidays, and what is the CEO's salary?"
    )
    assert [item.intent_type for item in result.intents] == [
        IntentType.POLICY_QUESTION,
        IntentType.POLICY_QUESTION,
        IntentType.POLICY_QUESTION,
    ]


def test_deterministic_classifier_treats_greeting_as_greeting():
    result = DeterministicIntentClassifier().classify("HI")
    assert result.intents[0].intent_type == IntentType.GREETING



@pytest.mark.asyncio
async def test_graph_runs_policy_intent_and_resets_turn_state():
    graph = build_read_only_graph()
    context = GraphContext(
        employee_id="E101",
        session_id=uuid4(),
        thread_id="thread-test",
        rag=FakeRAG(),
        database=FakeDatabase(),
        classifier=DeterministicIntentClassifier(),
    )
    result = await graph.ainvoke(
        {
            "messages": [],
            "current_user_message": "What is the sick leave policy?",
            "current_turn_id": "turn-1",
            "intent_results": {},
            "errors": (),
        },
        context=context,
        config={"configurable": {"thread_id": "thread-test"}},
    )
    assert result["final_response"].lower() == "answer generation is unavailable."
    assert len(result["intent_results"]) == 1


@pytest.mark.asyncio
async def test_graph_preserves_intent_order_for_multiple_read_intents():
    graph = build_read_only_graph()
    context = GraphContext(
        employee_id="E101",
        session_id=uuid4(),
        thread_id="thread-multi",
        rag=FakeRAG(),
        database=FakeDatabase(),
        classifier=DeterministicIntentClassifier(),
    )
    result = await graph.ainvoke(
        {
            "messages": [],
            "current_user_message": "Check my leave balance and sick leave policy",
            "current_turn_id": "turn-2",
            "intent_results": {},
            "errors": (),
        },
        context=context,
        config={"configurable": {"thread_id": "thread-multi"}},
    )
    ordered = sorted(
        result["intent_results"].values(),
        key=lambda item: item.sequence,
    )
    assert [item.sequence for item in ordered] == [1, 2]


@pytest.mark.asyncio
async def test_graph_does_not_repeat_previous_turn_intent_results():
    graph = build_read_only_graph()
    context = GraphContext(
        employee_id="E101",
        session_id=uuid4(),
        thread_id="thread-turn-reset",
        rag=FakeRAG(),
        database=FakeDatabase(),
        classifier=DeterministicIntentClassifier(),
    )
    config = {"configurable": {"thread_id": "thread-turn-reset"}}
    first = await graph.ainvoke(
        {
            "messages": [],
            "current_user_message": "Check my leave balance and sick leave policy",
            "intent_results": {},
            "errors": (),
        },
        context=context,
        config=config,
    )
    assert len(first["intent_results"]) == 2
    second = await graph.ainvoke(
        {
            "current_user_message": "What is the sick leave policy?",
            "intent_results": {},
            "errors": (),
        },
        context=context,
        config=config,
    )
    assert len(second["intent_results"]) == 1
    assert [item.intent_type for item in second["detected_intents"]] == [
        IntentType.POLICY_QUESTION
    ]
    assert "Leave balances:" not in second["final_response"]


@pytest.mark.asyncio
async def test_graph_omits_unsupported_message_when_policy_answer_exists():
    class MixedClassifier:
        def classify(self, message):
            return IntentList(
                intents=[
                    Intent(
                        intent_id="policy",
                        sequence=1,
                        intent_type=IntentType.POLICY_QUESTION,
                        text="sick leave policy",
                    ),
                    Intent(
                        intent_id="unsupported",
                        sequence=2,
                        intent_type=IntentType.UNSUPPORTED_ACTION,
                        text="tell me a joke",
                    ),
                ]
            )

    graph = build_read_only_graph()
    context = GraphContext(
        employee_id="E101",
        session_id=uuid4(),
        thread_id="thread-mixed-unsupported",
        rag=FakeRAG(),
        database=FakeDatabase(),
        classifier=MixedClassifier(),
    )
    result = await graph.ainvoke(
        {
            "messages": [],
            "current_user_message": "What is sick leave policy and tell me a joke?",
            "intent_results": {},
            "errors": (),
        },
        context=context,
        config={"configurable": {"thread_id": "thread-mixed-unsupported"}},
    )
    assert "Answer generation is unavailable." in result["final_response"]
    assert "outside the supported" not in result["final_response"]
    assert len(result["intent_results"]) == 2


@pytest.mark.asyncio
async def test_new_leave_application_during_confirmation_replaces_old_draft():
    graph = build_read_only_graph()
    context = GraphContext(
        employee_id="E101",
        session_id=uuid4(),
        thread_id="thread-replace-draft",
        rag=FakeRAG(),
        database=FakeDatabase(),
        classifier=DeterministicIntentClassifier(),
    )
    config = {"configurable": {"thread_id": "thread-replace-draft"}}
    await graph.ainvoke(
        {
            "messages": [],
            "current_user_message": "Apply for 3 days sick leave starting 2099-01-10",
            "intent_results": {},
            "errors": (),
        },
        context=context,
        config=config,
    )
    result = await graph.ainvoke(
        Command(
            resume="Applying for 50 days of casual leave",
            update={
                "current_user_message": "Applying for 50 days of casual leave",
                "intent_results": {},
                "errors": (),
            },
        ),
        context=context,
        config=config,
    )
    assert result["confirmation_state"]["status"] == "none"
    assert result["pending_leave"] == {}
    assert result["intent_results"]["leave-draft"].status == "validation_failed"
    assert "exceed" in result["final_response"].lower() or "capped" in result["final_response"].lower()


@pytest.mark.asyncio
async def test_leave_confirmation_can_be_cancelled_without_submission():
    graph = build_read_only_graph()
    context = GraphContext(
        employee_id="E101",
        session_id=uuid4(),
        thread_id="thread-cancel",
        rag=FakeRAG(),
        database=FakeDatabase(),
        classifier=DeterministicIntentClassifier(),
    )
    config = {"configurable": {"thread_id": "thread-cancel"}}
    result = await graph.ainvoke(
        {
            "messages": [],
            "current_user_message": "Apply for 3 days sick leave starting next Monday",
            "current_turn_id": "turn-1",
            "intent_results": {},
            "errors": (),
        },
        context=context,
        config=config,
    )
    assert getattr(result, "__interrupt__", None) is not None or result.get("confirmation_state", {}).get("status") == "awaiting_confirmation"

    state = await graph.aget_state(config)
    assert any(getattr(task, "interrupts", ()) for task in state.tasks)

    resumed = await graph.ainvoke(
        Command(resume="cancel"),
        context=context,
        config=config,
    )
    assert resumed["confirmation_state"]["status"] == "cancelled"
    assert resumed["submission_result"] == {}


@pytest.mark.asyncio
async def test_leave_modification_revalidates_with_fresh_confirmation():
    graph = build_read_only_graph()
    context = GraphContext(
        employee_id="E101",
        session_id=uuid4(),
        thread_id="thread-modify",
        rag=FakeRAG(),
        database=FakeDatabase(),
        classifier=DeterministicIntentClassifier(),
    )
    config = {"configurable": {"thread_id": "thread-modify"}}
    await graph.ainvoke(
        {
            "messages": [],
            "current_user_message": "Apply for 3 days sick leave starting next Monday",
            "current_turn_id": "turn-1",
            "intent_results": {},
            "errors": (),
        },
        context=context,
        config=config,
    )
    modified = await graph.ainvoke(
        Command(resume="make it 2 days"),
        context=context,
        config=config,
    )
    confirmation = modified.get("confirmation_state") or {}
    assert confirmation.get("status") == "awaiting_confirmation"
    assert modified["pending_leave"]["draft_version"] == 2
    assert modified["pending_leave"]["days"] == 2
    assert (modified.get("validation_result") or {}).get("status") == "SUBMITTED"


@pytest.mark.asyncio
async def test_in_memory_checkpoint_restores_state():
    graph = build_read_only_graph()
    context = GraphContext(
        employee_id="E101",
        session_id=uuid4(),
        thread_id="thread-checkpoint",
        rag=FakeRAG(),
        database=FakeDatabase(),
        classifier=DeterministicIntentClassifier(),
    )
    config = {"configurable": {"thread_id": "thread-checkpoint"}}
    await graph.ainvoke(
        {
            "messages": [],
            "current_user_message": "Check my leave balance",
            "current_turn_id": "turn-1",
            "intent_results": {},
            "errors": (),
        },
        context=context,
        config=config,
    )
    state = await graph.aget_state(config)
    assert state is not None
    assert state.config["configurable"]["thread_id"] == "thread-checkpoint"
