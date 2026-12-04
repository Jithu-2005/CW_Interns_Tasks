"""LangGraph read-only workflow construction."""

from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from app.graph.context import GraphContext
from app.graph.nodes import (
    classify_intents,
    compose_response,
    dispatch_intents,
    follow_up,
    greeting,
    leave_balance,
    leave_status,
    policy_qa,
    reset_turn,
    unsupported,
)
from app.graph.leave_nodes import prepare_leave_request
from app.graph.leave_nodes import await_confirmation
from app.graph.state import GraphState


def build_read_only_graph(checkpointer=None):
    graph = StateGraph(GraphState, context_schema=GraphContext)
    graph.add_node("reset_turn", reset_turn)
    graph.add_node("classify_intents", classify_intents)
    graph.add_node("policy_qa", policy_qa)
    graph.add_node("leave_balance", leave_balance)
    graph.add_node("leave_status", leave_status)
    graph.add_node("unsupported", unsupported)
    graph.add_node("greeting", greeting)
    graph.add_node("follow_up", follow_up)
    graph.add_node("leave_workflow", prepare_leave_request)
    graph.add_node("await_confirmation", await_confirmation)
    graph.add_node("compose_response", compose_response)

    graph.add_edge(START, "reset_turn")
    graph.add_edge("reset_turn", "classify_intents")
    graph.add_conditional_edges(
        "classify_intents",
        dispatch_intents,
        {
            "policy_qa": "policy_qa",
            "leave_balance": "leave_balance",
            "leave_status": "leave_status",
            "leave_workflow": "leave_workflow",
            "follow_up": "follow_up",
            "unsupported": "unsupported",
            "greeting": "greeting",
        },
    )
    graph.add_edge("policy_qa", "compose_response")
    graph.add_edge("follow_up", "compose_response")
    graph.add_edge("leave_balance", "compose_response")
    graph.add_edge("leave_status", "compose_response")
    graph.add_edge("leave_workflow", "await_confirmation")
    graph.add_conditional_edges(
        "await_confirmation",
        lambda state: (
            "leave_workflow"
            if (state.get("confirmation_state") or {}).get("status") == "needs_revalidation"
            else "compose_response"
        ),
        {
            "leave_workflow": "leave_workflow",
            "compose_response": "compose_response",
        },
    )
    graph.add_edge("unsupported", "compose_response")
    graph.add_edge("greeting", "compose_response")
    graph.add_edge("compose_response", END)
    return graph.compile(checkpointer=checkpointer or InMemorySaver())
