"""HTTP client the Streamlit UI uses to talk to the FastAPI backend (no Streamlit import, so it is testable)."""
from __future__ import annotations

import logging
from typing import Optional

import httpx

log = logging.getLogger("ui.api_client")


class ApiError(Exception):
    """A request to the backend failed. The message is safe to show to the user."""


class ApiClient:
    """Thin wrapper over the backend endpoints. The UI never touches the database or the LLM directly."""

    def __init__(self, base_url: str, timeout_s: float = 120.0,
                 transport: Optional[httpx.BaseTransport] = None):
        """Create the client.

        Args:
            base_url: Backend address, e.g. "http://localhost:8000".
            timeout_s: Request timeout. One chat turn can include several LLM calls with retries.
            transport: Optional httpx transport (tests pass a MockTransport).
        """
        self._http = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s, transport=transport)

    def _request(self, method: str, url: str, **kwargs) -> dict:
        """Send one request and return the JSON object, converting every failure into ApiError."""
        try:
            response = self._http.request(method, url, **kwargs)
            response.raise_for_status()
            return response.json()
        except httpx.TimeoutException as exc:
            log.warning("%s %s timed out", method, url)
            raise ApiError("The assistant took too long to reply. Your request may still have been "
                           "processed, so check its status before sending it again.") from exc
        except httpx.HTTPStatusError as exc:
            log.warning("%s %s -> HTTP %s", method, url, exc.response.status_code)
            raise ApiError(f"The server returned an error (HTTP {exc.response.status_code}).") from exc
        except (httpx.HTTPError, ValueError) as exc:  # connection refused, bad JSON, ...
            log.warning("%s %s failed: %s", method, url, exc)
            raise ApiError("Can't reach the HR assistant API. Is the backend running?") from exc

    def chat(self, session_id: str, message: str) -> dict:
        """Send one chat message (POST /chat).

        Args:
            session_id: Conversation key.
            message: User text.

        Returns:
            {"session_id", "reply", "intents", "draft_status", "request_id"}.

        Raises:
            ApiError: The backend is unreachable, timed out or returned an error.
        """
        return self._request("POST", "/chat", json={"session_id": session_id, "message": message})

    def history(self, session_id: str, limit: int = 100) -> list[dict]:
        """Read a conversation (GET /sessions/{session_id}/messages), oldest first.

        Args:
            session_id: Conversation key.
            limit: Maximum number of messages.

        Returns:
            A list of {"role", "content", "created_at"}.

        Raises:
            ApiError: The backend is unreachable, timed out or returned an error.
        """
        return self._request("GET", f"/sessions/{session_id}/messages", params={"limit": limit})["messages"]

    def list_sessions(self, limit: int = 30) -> list[dict]:
        """List recent saved conversations (GET /sessions), newest first.

        Args:
            limit: Maximum number of conversations to return.

        Returns:
            A list of {"session_id", "employee_id", "draft_status", "preview", "updated_at"}.

        Raises:
            ApiError: The backend is unreachable, timed out or returned an error.
        """
        return self._request("GET", "/sessions", params={"limit": limit})["sessions"]
