'''Groq-backed LLM client (free tier). JSON mode + temperature 0 for determinism.'''

from __future__ import annotations
import logging
from app.llm.base import LLMError, parse_json_object
from app.observability import observe_generation
log = logging.getLogger(__name__)

class GroqLLM:
    def __init__(self, api_key: str, model: str, timeout: float=30.0, max_retries: int=2) -> None:
        from groq import Groq
        self._client = Groq(api_key=api_key, timeout=timeout, max_retries=max_retries)
        self._model = model

    def complete_json(self, system: str, user: str) -> dict:
        try:
            with observe_generation(self._model) as observation:
                resp = self._client.chat.completions.create(model=self._model, messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': user}], temperature=0, max_tokens=1024, response_format={'type': 'json_object'})
                content = resp.choices[0].message.content or ''
                parsed = parse_json_object(content)
                if observation is not None:
                    usage = getattr(resp, 'usage', None)
                    if usage:
                        observation.update(usage_details={'input': getattr(usage, 'prompt_tokens', 0) or 0, 'output': getattr(usage, 'completion_tokens', 0) or 0, 'total': getattr(usage, 'total_tokens', 0) or 0}, output={'json_valid': True})
                    else:
                        observation.update(output={'json_valid': True})
                return parsed
        except Exception as exc:
            log.error('Groq call failed: %s: %s', type(exc).__name__, exc)
            raise LLMError(f'Groq request failed ({type(exc).__name__})') from exc


