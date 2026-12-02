
"""Streamlit chat UI for the HR Policy & Leave Assistant."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from frontend.client import (
    BackendError,
    backend_url,
    fetch_session_data,
    fetch_sessions,
    is_healthy,
    send_message,
)

AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"

st.set_page_config(
    page_title="HR Policy & Leave Assistant",
    page_icon="🗂️",
    layout="wide",
)


def _init_state() -> None:
    st.session_state.setdefault("session_id", None)
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("stage", "IDLE")
    st.session_state.setdefault("employee_id", None)


def _new_chat() -> None:
    for key in (
        "session_id",
        "messages",
        "stage",
        "employee_id",
    ):
        st.session_state.pop(key, None)


def _restore(session_id: str) -> None:
    """Restore an existing conversation from PostgreSQL."""

    try:
        session_data = fetch_session_data(session_id)
        history = session_data.get("messages", [])

        if not history:
            st.sidebar.warning("No stored messages for this session.")
            return

        st.session_state.session_id = session_id
        st.session_state.messages = [
            {
                "role": message["role"],
                "content": message["content"],
            }
            for message in history
        ]
        st.session_state.stage = session_data.get("stage", "IDLE")
        st.session_state.employee_id = session_data.get("employee_id")

    except BackendError as exc:
        st.sidebar.error(str(exc))


def _ask(message: str) -> None:
    """Send a message to the FastAPI backend."""

    st.session_state.messages.append(
        {"role": "user", "content": message}
    )

    try:
        with st.spinner("Thinking..."):
            data = send_message(
                message,
                st.session_state.session_id,
            )

        st.session_state.session_id = data["session_id"]
        st.session_state.stage = data.get("stage", "IDLE")
        st.session_state.employee_id = data.get("employee_id")

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": data["reply"],
            }
        )

    except BackendError as exc:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": f"⚠️ {exc}",
            }
        )


_init_state()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.header("Session")

    st.caption(f"Backend: {backend_url()}")

    if is_healthy():
        st.write("🟢 Backend online")
    else:
        st.error("🔴 Backend offline")

    st.write(
        f"**Employee:** {st.session_state.employee_id or 'not set yet'}"
    )

    st.write(f"**Stage:** {st.session_state.stage}")

    st.write(
        f"**Session ID:** `{st.session_state.session_id or 'new'}`"
    )

    if st.button("New chat", use_container_width=True):
        _new_chat()
        st.rerun()

    st.divider()

    with st.expander("Previous conversations", expanded=False):
        try:
            previous_sessions = fetch_sessions()

            if previous_sessions:
                labels = {
                    (
                        f"{item.get('title') or 'New conversation'} "
                        f"· {item['session_id'][:8]} "
                        f"· {item['updated_at'][:16]}"
                    ): item["session_id"]
                    for item in previous_sessions
                }

                selected = st.selectbox(
                    "Select a conversation",
                    list(labels.keys()),
                    key="previous_session_select",
                )

                if st.button(
                    "Resume selected conversation",
                    use_container_width=True,
                ):
                    _restore(labels[selected])
                    st.rerun()

            else:
                st.caption("No saved conversations yet.")

        except BackendError as exc:
            st.error(f"Could not load conversations: {exc}")


# --------------------------------------------------
# MAIN CHAT AREA
# --------------------------------------------------

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# --------------------------------------------------
# LEAVE CONFIRMATION
# --------------------------------------------------

if st.session_state.stage == AWAITING_CONFIRMATION:
    st.info("A leave request is waiting for your confirmation.")

    confirm_col, cancel_col = st.columns(2)

    if confirm_col.button(
        "✅ Confirm request",
        use_container_width=True,
    ):
        _ask("confirm")
        st.rerun()

    if cancel_col.button(
        "❌ Cancel",
        use_container_width=True,
    ):
        _ask("cancel")
        st.rerun()


# --------------------------------------------------
# CHAT INPUT
# --------------------------------------------------

if prompt := st.chat_input(
    "Ask a policy question, check a balance, or apply for leave..."
):
    if prompt.strip():
        _ask(prompt.strip())
        st.rerun()
