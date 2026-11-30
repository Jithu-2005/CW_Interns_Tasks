"""Deterministic normalisation of LLM-extracted slot text.

The LLM only *copies* what the user said ("next Monday", "three", "SL"); this module turns it into
real values. Dates are never computed by the model, so they are reproducible and testable.
"""
from __future__ import annotations

import math
import re
from datetime import date, datetime, timedelta
from typing import Optional

from dateutil import parser as dateutil_parser

_WEEKDAYS = {
    "monday": 0, "mon": 0, "tuesday": 1, "tue": 1, "tues": 1, "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thur": 3, "thurs": 3, "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5, "sunday": 6, "sun": 6,
}
_MONTH_RE = re.compile(
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b", re.IGNORECASE
)
_LEAVE_TYPE_ALIASES = {
    "annual": "annual", "annual leave": "annual", "al": "annual", "vacation": "annual", "pto": "annual",
    "sick": "sick", "sick leave": "sick", "sl": "sick", "medical": "sick",
    "casual": "casual", "casual leave": "casual", "cl": "casual",
}
_NUMBER_WORDS = {
    "a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}


_LEAVE_SUFFIX_RE = re.compile(r"\s+(leaves?|days?|offs?)$")


def normalize_leave_type(raw: str | None) -> Optional[str]:
    """Map user wording to a canonical leave type.

    Handles aliases ('SL', 'PTO', 'vacation'), case, extra spaces and plural/suffix forms
    ('Sick Leaves', 'casual days'). This is the alias normalisation that the Task 1 review
    found missing.

    Args:
        raw: Leave type as the user said it (copied by the LLM), e.g. "sick leaves".

    Returns:
        'annual' | 'sick' | 'casual' when recognised. Otherwise the cleaned text (e.g. 'maternity'),
        which `rules.validate` then rejects with UNSUPPORTED_LEAVE_TYPE. None for blank input.
    """
    if not raw or not raw.strip():
        return None
    cleaned = re.sub(r"\s+", " ", raw.strip().lower()).strip(" .")
    if cleaned in _LEAVE_TYPE_ALIASES:
        return _LEAVE_TYPE_ALIASES[cleaned]
    base = _LEAVE_SUFFIX_RE.sub("", cleaned)  
    return _LEAVE_TYPE_ALIASES.get(base, base)


def coerce_days(raw) -> Optional[float]:
    """int/float/'3'/'three' -> number. None if it is not a number at all.
    Fractions are returned as-is so the 'whole number' rule can reject them explicitly."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        value = float(raw)
    else:
        text = str(raw).strip().lower()
        try:
            value = float(text)
        except ValueError:
            if text in _NUMBER_WORDS:
                value = float(_NUMBER_WORDS[text])
            else:
                return None
    if not math.isfinite(value):
        return None
    return int(value) if value.is_integer() else value


def parse_date_text(text: str | None, today: date) -> Optional[date]:
    """Resolve phrases like 'next Monday', 'tomorrow', '2026-12-07', '7 Dec', '07/12/2026'.

    Conventions (documented in the README):
      * 'next <weekday>' / bare '<weekday>' -> first such day strictly AFTER today
      * 'this <weekday>' -> first such day on or after today
      * numeric dates are day-first (India): 07/12/2026 = 7 December
    Returns None when the text cannot be resolved (the assistant then asks again).
    """
    if not text or not text.strip():
        return None
    t = re.sub(r"\s+", " ", text.strip().lower()).rstrip(".,")
    t = re.sub(r"^(on|from|starting on|starting|starts on|start)\s+", "", t)

    if t == "today":
        return today
    if t == "tomorrow":
        return today + timedelta(days=1)
    if t == "day after tomorrow":
        return today + timedelta(days=2)

    m = re.fullmatch(r"(next|this|coming)?\s*([a-z]+)", t)
    if m and m.group(2) in _WEEKDAYS:
        qualifier, target = m.group(1), _WEEKDAYS[m.group(2)]
        delta = (target - today.weekday()) % 7
        if qualifier != "this":
            delta = delta or 7
        return today + timedelta(days=delta)

    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", t):
        try:
            return date.fromisoformat(t)
        except ValueError:
            return None

    m = re.fullmatch(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})", t)
    if m:
        try:
            return date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        except ValueError:
            return None

    if _MONTH_RE.search(t):  
        try:
            parsed = dateutil_parser.parse(t, dayfirst=True, default=datetime(today.year, 1, 1)).date()
        except (ValueError, OverflowError):
            return None
        if not re.search(r"\b(19|20)\d{2}\b", t) and parsed < today:  
            try:
                parsed = parsed.replace(year=parsed.year + 1)
            except ValueError:
                return None
        return parsed
    return None
