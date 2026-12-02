'''Deterministic natural-language date resolution (LLMs are unreliable at calendar math).'''

from __future__ import annotations
import re
from datetime import (date, datetime, timedelta)
from dateutil import parser as dparser
_WEEKDAYS = {'monday': 0, 'mon': 0, 'tuesday': 1, 'tue': 1, 'tues': 1, 'wednesday': 2, 'wed': 2, 'thursday': 3, 'thu': 3, 'thur': 3, 'thurs': 3, 'friday': 4, 'fri': 4, 'saturday': 5, 'sat': 5, 'sunday': 6, 'sun': 6}

def resolve_date(text: str | None, today: date) -> date | None:
    '''Return a concrete date for `text`, or None if it cannot be understood.

Semantics:
  * "next monday"  -> the first Monday strictly after today
  * "monday"/"this monday"/"on monday" -> first Monday on or after today
'''

    if not text:
        return
    t = re.sub('\\s+', ' ', text.strip().lower())
    t = re.sub('^(on|from|starting|start|beginning)\\s+', '', t)
    if re.fullmatch('\\d{4}-\\d{1,2}-\\d{1,2}', t):
        try:
            y, m, d = (int(x) for x in t.split('-'))
        except ValueError:
            return
        return date(y, m, d)
    if t == 'today':
        return today
    if t == 'tomorrow':
        return today + timedelta(days=1)
    if t == 'day after tomorrow':
        return today + timedelta(days=2)
    if t == 'yesterday':
        return today - timedelta(days=1)
    if (m := re.fullmatch('in (\\d{1,3}) days?', t)):
        return today + timedelta(days=int(m.group(1)))
    if (m := re.fullmatch('(next|this|coming)?\\s*([a-z]+)', t)):
        qualifier, word = m.group(1), m.group(2)
        if word in _WEEKDAYS:
            delta = (_WEEKDAYS[word] - today.weekday()) % 7
            if qualifier == 'next' and delta == 0:
                delta = 7
            return today + timedelta(days=delta)
    try:
        parsed = dparser.parse(t, dayfirst=True, default=datetime(today.year, today.month, today.day))
    except (ValueError, OverflowError, dparser.ParserError):
        return
    return parsed.date()

