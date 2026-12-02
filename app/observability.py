'''Optional Langfuse tracing with privacy-conscious, low-cardinality metadata.'''

from __future__ import annotations
from contextlib import contextmanager, ExitStack
import logging
import os
from typing import Iterator, Any
log = logging.getLogger(__name__)

@contextmanager
def observe_chat_turn(session_id: str, thread_id: str | None) -> Iterator[Any]:
    '''Create one trace per chat turn; raw chat content is not captured automatically.'''

    if not (os.getenv('LANGFUSE_PUBLIC_KEY', '').strip() and os.getenv('LANGFUSE_SECRET_KEY', '').strip()):
        yield None
        return
    try:
        from langfuse import get_client, propagate_attributes
        client = get_client()
    except Exception as exc:
        log.warning('Langfuse initialization unavailable: %s', type(exc).__name__)
        yield None
    stack = ExitStack()
    try:
        span = stack.enter_context(client.start_as_current_observation(as_type='span', name='hr-assistant-chat-turn', metadata={'thread_id': str(thread_id or ''), 'component': 'hr-leave-assistant'}))
        stack.enter_context(propagate_attributes(session_id=session_id, metadata={'thread_id': str(thread_id or ''), 'application': 'hr-leave-assistant'}))
    except Exception as exc:
        try:
            stack.close()
        except Exception:
            pass
        log.warning('Langfuse observation unavailable: %s', type(exc).__name__)
        yield None
    try:
        yield span
    finally:
        try:
            stack.close()
        except Exception as exc:
            log.warning('Langfuse span finalization failed: %s', type(exc).__name__)

@contextmanager
def observe_generation(model: str) -> Iterator[Any]:
    '''Create a model generation observation without allowing telemetry to break inference.'''

    if not (os.getenv('LANGFUSE_PUBLIC_KEY', '').strip() and os.getenv('LANGFUSE_SECRET_KEY', '').strip()):
        yield None
        return
    stack = ExitStack()
    try:
        from langfuse import get_client
        generation = stack.enter_context(get_client().start_as_current_observation(as_type='generation', name='groq-json-completion', model=model, metadata={'provider': 'groq', 'response_format': 'json_object'}))
    except Exception as exc:
        try:
            stack.close()
        except Exception:
            pass
        log.warning('Langfuse generation initialization unavailable: %s', type(exc).__name__)
        yield None
    try:
        yield generation
    finally:
        try:
            stack.close()
        except Exception as exc:
            log.warning('Langfuse generation finalization failed: %s', type(exc).__name__)

def flush_langfuse() -> None:
    if not (os.getenv('LANGFUSE_PUBLIC_KEY', '').strip() and os.getenv('LANGFUSE_SECRET_KEY', '').strip()):
        return
    try:
        from langfuse import get_client
        get_client().flush()
        return
    except Exception as exc:
        log.warning('Langfuse flush failed: %s', type(exc).__name__)

def record_retrieval(*, retrieved_chunks: list[dict[str, Any]], answerable: bool, degraded: bool) -> None:
    '''Record privacy-safe RAG retrieval metadata in the active Langfuse span.'''

    try:
        from langfuse import get_client
        client = get_client()
        client.update_current_span(metadata={'component': 'policy-rag', 'retrieved_chunks': retrieved_chunks, 'retrieved_count': len(retrieved_chunks), 'answerable': answerable, 'degraded': degraded})
        return
    except Exception as exc:
        log.warning('Langfuse retrieval metadata update failed: %s', type(exc).__name__)

