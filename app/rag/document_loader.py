"""Read only the five approved policy source documents."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from app.rag.schemas import PolicyDocument

POLICY_FILES = frozenset(
    {
        "leave_policy.md",
        "wfh_policy.md",
        "holiday_calendar.md",
        "travel_and_expense_policy.md",
        "benefits_and_workplace_policy.md",
    }
)
_METADATA = {
    "document_id": re.compile(r"(?im)^\s*\*\*Document ID:\*\*\s*(.*?)\s*$"),
    "document_version": re.compile(r"(?im)^\s*\*\*Version:\*\*\s*(.*?)\s*$"),
    "effective_date": re.compile(r"(?im)^\s*\*\*Effective Date:\*\*\s*(.*?)\s*$"),
    "owner": re.compile(r"(?im)^\s*\*\*Owner:\*\*\s*(.*?)\s*$"),
}


def policy_directory(project_root: Path | None = None) -> Path:
    root = project_root or Path(__file__).resolve().parents[2]
    return root / "task_data" / "policies"


def load_policy_documents(project_root: Path | None = None) -> list[PolicyDocument]:
    """Load and validate the allowlisted policy files; never scan task_data."""
    directory = policy_directory(project_root).resolve()
    documents: list[PolicyDocument] = []
    for filename in sorted(POLICY_FILES):
        path = (directory / filename).resolve()
        if path.parent != directory or not path.is_file():
            raise FileNotFoundError(f"Required policy document is missing: {filename}")
        raw = path.read_bytes()
        markdown = raw.decode("utf-8-sig")
        title_match = re.search(r"(?m)^#\s+(.+?)\s*$", markdown)
        if title_match is None:
            raise ValueError(f"Policy document has no H1 title: {filename}")
        values = {
            key: (match.group(1).strip() if (match := pattern.search(markdown)) else None)
            for key, pattern in _METADATA.items()
        }
        documents.append(
            PolicyDocument(
                source_file=filename,
                document_id=values["document_id"],
                document_title=title_match.group(1).strip(),
                document_version=values["document_version"],
                effective_date=_iso_date(values["effective_date"]),
                owner=values["owner"],
                content_hash=hashlib.sha256(raw).hexdigest(),
                markdown=markdown,
            )
        )
    return documents


def _iso_date(value: str | None) -> str | None:
    if not value:
        return None
    from datetime import datetime

    for fmt in ("%B %d, %Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            pass
    return value
