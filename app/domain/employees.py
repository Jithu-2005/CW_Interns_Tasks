"""Read-only employee directory (mock HRIS) loaded once from data/employees.json."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class Employee:
    """One employee and their annual leave allotments."""

    employee_id: str
    name: str
    department: str
    balances: dict  


def normalize_employee_id(raw: str | None) -> Optional[str]:
    """Canonicalise a user-typed employee ID: trims spaces and upper-cases (' e101 ' -> 'E101').

    Args:
        raw: ID as typed by the user or extracted by the LLM. May be None or blank.

    Returns:
        The normalised ID, or None when nothing usable was given.
    """
    return raw.strip().upper() if raw and raw.strip() else None


class EmployeeDirectory:
    """Read-only mock HRIS backed by data/employees.json."""

    def __init__(self, path: Path):
        """Load employees.json once at start-up."""
        rows = json.loads(Path(path).read_text(encoding="utf-8"))
        self._by_id = {
            r["employee_id"].upper(): Employee(r["employee_id"].upper(), r["name"], r["department"], dict(r["balances"]))
            for r in rows
        }
        self._by_name = {" ".join(emp.name.lower().split()): emp for emp in self._by_id.values()}

    def get(self, employee_id: str | None) -> Optional[Employee]:
        """Look up an employee by ID (case-insensitive).

        Args:
            employee_id: Raw or normalised employee ID.

        Returns:
            The `Employee`, or None if the ID is blank or unknown. Never raises for bad input.
        """
        key = normalize_employee_id(employee_id)
        return self._by_id.get(key) if key else None

    def find_by_name(self, name: str | None) -> Optional[Employee]:
        """Look up an employee by exact full name (case- and whitespace-insensitive)."""
        if not name or not name.strip():
            return None
        key = " ".join(name.strip().lower().split())
        return self._by_name.get(key)

    def find_in_text(self, text: str) -> Optional[Employee]:
        """Find a uniquely mentioned employee full name in `text`, ignoring 'not <name>' clauses."""
        if not text:
            return None
        cleaned = re.sub(r"\bnot\s+[a-z]+\s+[a-z]+\b", " ", text.lower())
        cleaned = " ".join(cleaned.split())
        matches = [
            emp for norm_name, emp in self._by_name.items()
            if re.search(rf"\b{re.escape(norm_name)}\b", cleaned)
        ]
        return matches[0] if len(matches) == 1 else None
