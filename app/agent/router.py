'''LLM-based multi-intent router. The LLM only *classifies*; it never executes anything.'''

from __future__ import annotations
import logging
import re
from dataclasses import dataclass
from typing import Any
from app.agent.prompts import ROUTER_SYSTEM
from app.llm.base import LLMClient
log = logging.getLogger(__name__)
INTENT_TYPES = {'apply_leave', 'unsupported', 'cancel_draft', 'leave_status', 'check_balance', 'policy_question'}
_WORD_NUMS = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10}
_LEAVE_SYNONYMS = {'annual': 'annual', 'al': 'annual', 'vacation': 'annual', 'paid': 'annual', 'earned': 'annual', 'sick': 'sick', 'sl': 'sick', 'medical': 'sick', 'casual': 'casual', 'cl': 'casual'}
EMPLOYEE_ID_RE = re.compile('\\bE\\d{3}\\b', re.IGNORECASE)
REQUEST_ID_RE = re.compile('\\bLR-\\d{3,}\\b', re.IGNORECASE)

@dataclass
class Intent:
    type: 'str'
    question: 'str | None' = None
    leave_type: 'str | None' = None
    start_date_text: 'str | None' = None
    days: 'Any' = None
    request_id: 'str | None' = None
    text: 'str | None' = None

def normalize_days(value: Any) -> Any:
    '''int for whole numbers; otherwise keep the raw value so validation can reject it explicitly.'''

    if value is None or value == '':
        return
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        if float(value).is_integer():
            return int(value)
        return float(value)
    s = str(value).strip().lower()
    if s in _WORD_NUMS:
        return _WORD_NUMS[s]
    try:
        f = float(s)
        if f.is_integer():
            return int(f)
        return f
    except ValueError:
        return s

def normalize_leave_type(value: Any) -> str | None:
    if not value or str(value).strip().lower() in {'none', 'null'}:
        return
    v = str(value).strip().lower().replace(' leave', '')
    return _LEAVE_SYNONYMS.get(v, 'other')

def _opt_str(value: Any) -> str | None:
    s = str(value).strip() if value is not None else ''
    if s.lower() in {'', 'none', 'null'}:
        return
    return s

def parse_intents(data: dict) -> list[Intent]:
    out = []
    for raw in data.get('intents') or []:
        if not isinstance(raw, dict) or raw.get('type') not in INTENT_TYPES:
            log.warning('router: dropping malformed intent %r', raw)
            continue
        t = raw['type']
        if t == 'policy_question':
            q = _opt_str(raw.get('question'))
            if q:
                out.append(Intent(t, question=q))
                continue
            continue
        if t == 'apply_leave':
            out.append(Intent(t, leave_type=normalize_leave_type(raw.get('leave_type')), start_date_text=_opt_str(raw.get('start_date_text')), days=normalize_days(raw.get('days'))))
            continue
        if t == 'leave_status':
            out.append(Intent(t, request_id=_opt_str(raw.get('request_id'))))
            continue
        if t == 'unsupported':
            out.append(Intent(t, text=_opt_str(raw.get('text')) or 'that request'))
            continue
        out.append(Intent(t))
        continue
    return out

class IntentRouter:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def route(self, message: str, context: str) -> list[Intent]:
        user = f'{context}\n\nLatest user message:\n"""\n{message}\n"""\n\nReturn the JSON object now.'
        data = self.llm.complete_json(ROUTER_SYSTEM, user)
        intents = parse_intents(data)
        log.info('router intents=%s', [(i.type, i.question or (i.leave_type or i.request_id)) for i in intents])
        return intents


