'''Thin HTTP client for the FastAPI backend. No Streamlit imports, so it is unit-testable offline.'''

from __future__ import annotations
import os
from typing import Any
import httpx
DEFAULT_BACKEND_URL = 'http://127.0.0.1:8000'
DEFAULT_TIMEOUT = 60.0

class BackendError(Exception):
    '''Any problem talking to the backend. The message is safe to show to the user.'''

def backend_url() -> str:
    return os.getenv('BACKEND_URL', DEFAULT_BACKEND_URL).rstrip('/')

def _request(method: str, url: str, *, transport: httpx.BaseTransport | None=None, timeout: float=DEFAULT_TIMEOUT, **kwargs: Any) -> Any:
    try:
        with httpx.Client(timeout=timeout, transport=transport) as client:
            resp = client.request(method, url, **kwargs)
    except httpx.TimeoutException:
        raise BackendError('The assistant took too long to respond. Please try again.') from None
    except httpx.HTTPError:
        raise BackendError(f'Cannot reach the backend at {url.split('/', 3)[0]}//{url.split('/', 3)[2]}. Is it running?') from None
    if resp.status_code == 422:
        raise BackendError('That message was not accepted (it must be 1-2000 characters).')
    if resp.status_code >= 400:
        raise BackendError(f'The backend returned an error ({resp.status_code}). Please try again.')
    try:
        return resp.json()
    except ValueError:
        raise BackendError('The backend returned an unreadable response.') from None

def send_message(message: str, session_id: str | None, base_url: str | None=None, **kw: Any) -> dict:
    '''POST /chat. Returns the backend JSON: session_id, reply, intents, stage, employee_id, draft, request_id.'''

    payload = {'message': message}
    if session_id:
        payload['session_id'] = session_id
    return _request('POST', f'{base_url or backend_url()}/chat', json=payload, **kw)

def fetch_sessions(base_url: str | None=None, **kw: Any) -> list[dict]:
    data = _request('GET', f'{base_url or backend_url()}/sessions', **kw)
    return list(data.get('sessions', []))

def fetch_history(session_id: str, base_url: str | None=None, **kw: Any) -> list[dict]:
    '''GET /sessions/{id}/history. Returns a list of {role, content, created_at}.'''

    data = _request('GET', f'{base_url or backend_url()}/sessions/{session_id}/history', **kw)
    return list(data.get('messages', []))

def fetch_session_data(session_id: str, base_url: str | None=None, **kw: Any) -> dict:
    return _request('GET', f'{base_url or backend_url()}/sessions/{session_id}/history', **kw)

def is_healthy(base_url: str | None=None, **kw: Any) -> bool:
    try:
        return _request('GET', f'{base_url or backend_url()}/health', timeout=5.0, **kw).get('status') == 'ok'
    except BackendError:
        return False

