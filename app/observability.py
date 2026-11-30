"""Langfuse integration behind a tiny facade.

* Keys present + `langfuse` installed -> real tracing (@observe spans, Groq generations).
* Otherwise -> every helper here is a harmless no-op, so the app and the tests never depend on it.

Trace layout produced for every chat turn:
    chat_turn                       (session_id, input, output)
    |- planner                      -> generation "planner-llm" (Groq)
    |- rag.answer (per question)    -> generation "policy-answer-llm" (Groq)
    |- tool.get_balances / tool.validate_leave / tool.submit_leave / tool.get_request ...
"""
from __future__ import annotations

import logging
import os
from typing import Any, Callable

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

log = logging.getLogger("observability")


def _keys_present() -> bool:
    """True when both Langfuse keys are set and tracing is not switched off."""
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")) and os.getenv(
        "LANGFUSE_ENABLED", "true"
    ).lower() not in {"0", "false", "no"}


ENABLED = False
try:
    if _keys_present():
        from langfuse import get_client, observe  

        ENABLED = True
        log.info("Langfuse tracing enabled")
    else:
        raise ImportError("langfuse keys not configured")
except Exception as exc:  
    log.info("Langfuse tracing disabled (%s)", exc)

    def observe(*dargs: Any, **dkwargs: Any) -> Callable:  
        """No-op stand-in supporting both `@observe` and `@observe(name=...)`."""
        if len(dargs) == 1 and callable(dargs[0]) and not dkwargs:
            return dargs[0]
        return lambda fn: fn

    def get_client() -> None:  
        """No-op stand-in for the Langfuse client."""
        return None


def update_trace(**kwargs: Any) -> None:
    """Attach session_id / input / output / metadata to the current trace."""
    if not ENABLED:
        return
    try:
        get_client().update_current_trace(**kwargs)
    except Exception:  
        log.debug("update_trace failed", exc_info=True)


def update_span(**kwargs: Any) -> None:
    """Attach input / output / metadata to the current span (no-op when tracing is off)."""
    if not ENABLED:
        return
    try:
        get_client().update_current_span(**kwargs)
    except Exception:
        log.debug("update_span failed", exc_info=True)


def score_trace(name: str, value: float | str, *, data_type: str | None = None,
                comment: str | None = None, metadata: Any = None) -> None:
    """Attach a Langfuse evaluation score to the current trace (no-op when tracing is off)."""
    if not ENABLED:
        return
    try:
        get_client().score_current_trace(
            name=name, value=value, data_type=data_type, comment=comment, metadata=metadata
        )
    except Exception:
        log.debug("score_trace failed", exc_info=True)


def score_span(name: str, value: float | str, *, data_type: str | None = None,
               comment: str | None = None, metadata: Any = None) -> None:
    """Attach a Langfuse evaluation score to the current span (no-op when tracing is off)."""
    if not ENABLED:
        return
    try:
        get_client().score_current_span(
            name=name, value=value, data_type=data_type, comment=comment, metadata=metadata
        )
    except Exception:
        log.debug("score_span failed", exc_info=True)


def flush() -> None:
    """Send buffered events (call on shutdown)."""
    if not ENABLED:
        return
    try:
        get_client().flush()
    except Exception:
        log.debug("flush failed", exc_info=True)
