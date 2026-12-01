"""Small HTTPX client for the existing FastAPI endpoints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx


@dataclass(frozen=True, slots=True)
class APIResult:
    ok: bool
    status_code: int
    data: dict[str, Any]


class APIClient:
    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 45.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        transport_kwargs = {"timeout": timeout_seconds}
        if transport is not None:
            transport_kwargs["transport"] = transport
        self.client = httpx.Client(**transport_kwargs)

    def close(self) -> None:
        self.client.close()

    def health(self) -> APIResult:
        return self._request("GET", "/health")

    def ready(self) -> APIResult:
        return self._request("GET", "/health/ready")

    def create_session(self, employee_id: str) -> APIResult:
        return self._request(
            "POST",
            "/api/v1/sessions",
            json={"employee_id": employee_id},
        )

    def send_message(self, session_id: str, message: str) -> APIResult:
        return self._request(
            "POST",
            f"/api/v1/sessions/{session_id}/messages",
            json={"message": message},
        )

    def _request(
        self,
        method: str,
        path: str,
        **kwargs: Any,
    ) -> APIResult:
        try:
            response = self.client.request(
                method,
                f"{self.base_url}{path}",
                **kwargs,
            )
        except httpx.TimeoutException:
            return APIResult(False, 504, {"detail": "Backend request timed out."})
        except httpx.HTTPError:
            return APIResult(False, 503, {"detail": "Backend is unavailable."})

        try:
            data = response.json()
        except ValueError:
            data = {"detail": "Backend returned an invalid response."}
        if not isinstance(data, dict):
            data = {"detail": "Backend returned an invalid response."}
        return APIResult(
            response.is_success,
            response.status_code,
            data,
        )
