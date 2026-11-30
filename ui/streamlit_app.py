"""Streamlit chat UI:  streamlit run ui/streamlit_app.py   (start the FastAPI backend first).

The UI is a thin client: all rules, confirmation checks and database writes stay in the backend.
"""
from __future__ import annotations

import os
import re
import sys
import uuid
from pathlib import Path
from typing import Optional

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # `streamlit run` only adds ui/

from ui.api_client import ApiClient, ApiError  # noqa: E402

try:  # read API_BASE_URL from .env when python-dotenv is available
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
UI_TIMEOUT_S = float(os.getenv("UI_REQUEST_TIMEOUT_SECONDS", "120"))
_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@st.cache_resource
def get_client() -> ApiClient:
    """Return one shared HTTP client per Streamlit server process."""
    return ApiClient(API_BASE_URL, UI_TIMEOUT_S)


def to_markdown(text: str) -> str:
    """Keep the backend's line breaks and stop '$' amounts being rendered as LaTeX."""
    return text.replace("$", "\\$").replace("\n", "  \n")


def new_session_id() -> str:
    """Return a random, hard-to-guess conversation key."""
    return uuid.uuid4().hex


def init_state() -> None:
    """Pick the session ID (kept in the URL, so a page reload resumes it) and load its history once."""
    if "session_id" not in st.session_state:
        from_url = st.query_params.get("session_id", "")
        st.session_state.session_id = from_url if _SESSION_RE.match(from_url) else new_session_id()
        st.session_state.messages = None  # not loaded yet
        st.session_state.draft_status = None
    st.query_params["session_id"] = st.session_state.session_id
    if st.session_state.messages is None:
        try:
            st.session_state.messages = get_client().history(st.session_state.session_id)
        except ApiError as exc:
            st.error(str(exc))  # stays None, so the next rerun tries again


def reset_session() -> None:
    """Button callback: start a new, empty conversation."""
    st.session_state.session_id = new_session_id()
    st.session_state.messages = []
    st.session_state.draft_status = None


def resume_session(session_id: str, draft_status: Optional[str] = None) -> None:
    """Switch to a previously saved conversation and mark its messages for reload."""
    st.session_state.session_id = session_id
    st.session_state.messages = None
    st.session_state.draft_status = draft_status
    st.query_params["session_id"] = session_id


def queue_reply(text: str) -> None:
    """Button callback: send `text` ('confirm' / 'cancel') on the next rerun."""
    st.session_state.quick_reply = text


def send(message: str) -> None:
    """Send one message to the backend and record both sides of the exchange."""
    if st.session_state.messages is None:
        st.session_state.messages = []
    st.session_state.messages.append({"role": "user", "content": message})
    try:
        with st.spinner("Thinking..."):
            data = get_client().chat(st.session_state.session_id, message)
    except ApiError as exc:
        st.session_state.messages.append({"role": "assistant", "content": f"⚠️ {exc}"})
        return
    st.session_state.messages.append({"role": "assistant", "content": data["reply"]})
    st.session_state.draft_status = data.get("draft_status")


def main() -> None:
    """Render the page: sidebar, history, chat input and the confirm / cancel buttons."""
    st.set_page_config(page_title="HR Policy & Leave Assistant", page_icon="🗂️")
    st.title("HR Policy & Leave Assistant")
    init_state()

    with st.sidebar:
        st.button("New conversation", on_click=reset_session)
        st.caption(f"Session: `{st.session_state.session_id}`")
        with st.expander("Previous conversations", expanded=False):
            try:
                sessions = get_client().list_sessions()
                backend_offline = False
            except ApiError:
                sessions = []
                backend_offline = True
            if backend_offline:
                st.caption("Previous conversations unavailable while backend is offline.")
            elif sessions:
                options = {}
                for s in sessions:
                    label = f"{s['preview']} · {s['session_id'][:7]}"
                    if label in options:
                        label = f"{s['preview']} · {s['session_id']}"
                    options[label] = s
                selected_label = st.selectbox(
                    "Select a conversation", list(options.keys()), key="selected_prev_session"
                )
                if st.button("Resume selected conversation"):
                    chosen = options[selected_label]
                    resume_session(chosen["session_id"], chosen.get("draft_status"))
                    st.rerun()
            else:
                st.caption("No previous conversations yet.")
        st.markdown("**Try**\n- I'm E101. What is my leave balance?\n"
                    "- What are the December holidays?\n- Apply 2 sick days next Monday")

    prompt = st.chat_input("Ask about policies, balances, or apply for leave...", max_chars=2000)
    clicked = st.session_state.pop("quick_reply", None)  # set by the buttons below
    message = (clicked or prompt or "").strip()
    if message:
        send(message)

    for item in st.session_state.messages or []:
        with st.chat_message(item["role"]):
            st.markdown(to_markdown(item["content"]))

    if st.session_state.draft_status == "AWAITING_CONFIRMATION":
        left, right = st.columns(2)
        left.button("Confirm", type="primary", on_click=queue_reply, args=("confirm",))
        right.button("Cancel", on_click=queue_reply, args=("cancel",))


main()
