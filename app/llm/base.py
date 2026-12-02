'''LLM abstraction. The rest of the app depends only on `LLMClient.complete_json`.'''

from __future__ import annotations
import json
import re
from typing import Protocol

class LLMError(Exception):
    '''Raised for any model failure (network, quota, bad output, missing key).'''

class LLMClient(Protocol):
    def complete_json(self, system: str, user: str) -> dict:
        '''Return a parsed JSON object produced by the model. Raise LLMError on failure.'''


def parse_json_object(text: str) -> dict:
    '''Parse a JSON object out of model output (tolerates code fences / stray prose).'''

    cleaned = (text or '').strip()
    cleaned = re.sub('^```(?:json)?\\s*|\\s*```$', '', cleaned, flags=re.IGNORECASE)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find('{'), cleaned.rfind('}')
        if start == -1 or end <= start:
            raise LLMError('Model did not return JSON') from None
        try:
            data = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError:
            raise LLMError('Model returned malformed JSON') from None
    if not isinstance(data, dict):
        raise LLMError('Model JSON was not an object')
    return data

class UnavailableLLM:
    '''Used when no API key is configured: every call fails gracefully.'''

    def __init__(self, reason: str='GROQ_API_KEY is not configured') -> None:
        self._reason = reason

    def complete_json(self, system: str, user: str) -> dict:
        raise LLMError(self._reason)


