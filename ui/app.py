"""Streamlit chat UI for the existing FastAPI HR assistant."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from .api_client import APIClient
except ImportError:
    from ui.api_client import APIClient

EMPLOYEE_FILE = Path(__file__).resolve().parents[1] / "task_data" / "employees.json"
DEFAULT_API_URL = "http://127.0.0.1:8000"


@st.cache_data
def load_employees() -> list[dict]:
    return json.loads(EMPLOYEE_FILE.read_text(encoding="utf-8"))


def init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "session" not in st.session_state:
        st.session_state.session = None
    if "pending_action" not in st.session_state:
        st.session_state.pending_action = None
    if "pending_confirmation_index" not in st.session_state:
        st.session_state.pending_confirmation_index = None
    if "api_client" not in st.session_state:
        base_url = os.getenv("HR_API_BASE_URL", DEFAULT_API_URL)
        st.session_state.api_client = APIClient(base_url)


def status_label(status: str) -> str:
    labels = {
        "completed": "Completed",
        "awaiting_user_input": "Awaiting your input",
        "cancelled": "Cancelled",
        "validation_failed": "Validation failed",
        "unavailable": "Unavailable",
        "generation_unavailable": "Generation unavailable",
    }
    return labels.get(status, status.replace("_", " ").title())


def append_message(role: str, content: str, citations: list[dict] | None = None) -> None:
    st.session_state.messages.append(
        {"role": role, "content": content, "citations": citations or []}
    )


def render_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        citations = message.get("citations") or []
        if citations:
            with st.expander("Sources"):
                for citation in citations:
                    title = citation.get("document_title", "Policy")
                    section = citation.get("section_path", "Section")
                    label = citation.get("label", "")
                    st.caption(f"{label} {title} - {section}")


def safe_error(result) -> str:
    detail = result.data.get("detail")
    if isinstance(detail, str):
        return detail
    return "The backend request failed."


def create_session(employee: dict) -> None:
    client: APIClient = st.session_state.api_client
    result = client.create_session(employee["employee_id"])
    if not result.ok:
        st.error(safe_error(result))
        return
    st.session_state.session = result.data
    st.session_state.messages = []
    st.session_state.pending_action = None
    st.session_state.pending_confirmation_index = None
    append_message(
        "assistant",
        f"Session ready for {employee['name']} ({employee['employee_id']}).",
    )


def send_chat(message: str) -> None:
    session = st.session_state.session
    if session is None:
        st.error("Create a session before sending a message.")
        return

    append_message("user", message)
    client: APIClient = st.session_state.api_client
    done_data: dict = {}
    stream_error: str | None = None
    citations: list = []

    with st.chat_message("assistant"):
        status_placeholder = st.empty()

        def _token_stream():
            nonlocal done_data, stream_error, citations
            for evt in client.stream_message(session["session_id"], message):
                name = evt.get("event")
                data = evt.get("data") or {}
                if name == "status":
                    status_placeholder.caption(data.get("message", "Processing..."))
                elif name == "sources":
                    citations = data.get("citations") or []
                elif name == "token":
                    token = data.get("token", "")
                    if token:
                        yield token
                elif name == "done":
                    done_data = data
                    status_placeholder.empty()
                elif name == "error":
                    stream_error = data.get("detail", "Streaming request failed.")
                    status_placeholder.empty()

        streamed_text = st.write_stream(_token_stream())

    if stream_error is not None:
        append_message("assistant", stream_error)
        st.session_state.pending_action = None
        _remove_pending_confirmation()
        return

    final_citations = done_data.get("citations") or citations
    final_message = done_data.get("assistant_message") or (
        streamed_text if isinstance(streamed_text, str) else "No response was returned."
    )
    pending_action = done_data.get("pending_action")
    _remove_pending_confirmation()
    st.session_state.pending_action = pending_action
    append_message("assistant", final_message, final_citations)
    if pending_action is not None:
        st.session_state.pending_confirmation_index = len(st.session_state.messages) - 1
    st.session_state.last_status = done_data.get("status")


def _remove_pending_confirmation() -> None:
    index = st.session_state.get("pending_confirmation_index")
    if index is not None and 0 <= index < len(st.session_state.messages):
        st.session_state.messages.pop(index)
    st.session_state.pending_confirmation_index = None


def render_pending_action() -> None:
    pending = st.session_state.pending_action
    if not pending:
        return

    st.subheader("Leave confirmation")
    st.write(
        f"{pending['leave_type'].title()} leave | "
        f"{pending['start_date']} | {pending['days']} day(s)"
    )
    st.caption(
        f"Status: {pending['status']} | Draft version: {pending['draft_version']}"
    )

    columns = st.columns(3)
    if "confirm" in pending["allowed_actions"]:
        if columns[0].button("Confirm", use_container_width=True):
            send_chat("Confirm")
            st.rerun()
    if "cancel" in pending["allowed_actions"]:
        if columns[2].button("Cancel", use_container_width=True):
            send_chat("Cancel")
            st.rerun()
    if "modify" in pending["allowed_actions"]:
        with st.expander("Modify draft"):
            leave_type = st.selectbox(
                "Leave type",
                ["annual", "sick", "casual"],
                index=["annual", "sick", "casual"].index(
                    pending["leave_type"]
                ),
                key=f"modify_type_{pending['draft_version']}",
            )
            start_date = st.date_input(
                "Start date",
                key=f"modify_date_{pending['draft_version']}",
            )
            days = st.number_input(
                "Days",
                min_value=1,
                step=1,
                value=pending["days"],
                key=f"modify_days_{pending['draft_version']}",
            )
            if st.button("Submit modification", use_container_width=True):
                send_chat(
                    f"Modify to {leave_type} leave starting "
                    f"{start_date.isoformat()} for {int(days)} days"
                )
                st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="HR Policy & Leave Assistant",
        page_icon="HR",
        layout="wide",
    )
    init_state()

    st.title("HR Policy & Leave Assistant")

    employees = load_employees()
    employee_options = {
        f"{employee['name']} ({employee['employee_id']})": employee
        for employee in employees
    }

    with st.sidebar:
        st.header("Demo employee")
        selected_label = st.selectbox(
            "Select employee",
            list(employee_options),
        )
        selected = employee_options[selected_label]

        if st.button("Create new session", use_container_width=True):
            create_session(selected)

        session = st.session_state.session
        if session:
            st.caption(f"Session: {session['session_id']}")
            st.caption(f"Employee: {session['employee_id']}")

        if st.button("Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending_action = None
            st.session_state.pending_confirmation_index = None

        client: APIClient = st.session_state.api_client
        ready = client.ready()
        if ready.ok:
            st.success("Backend ready")
        else:
            st.warning("Backend not ready")

    for message in st.session_state.messages:
        render_message(message)

    render_pending_action()

    if st.session_state.get("last_status"):
        st.caption(status_label(st.session_state.last_status))

    prompt = st.chat_input("Ask about policies or apply for leave")
    if prompt:
        send_chat(prompt)
        st.rerun()


if __name__ == "__main__":
    main()
