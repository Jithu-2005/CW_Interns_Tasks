"""Leave submission idempotency unit tests."""

from datetime import date
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.services.leave_service import LeaveDraft, LeaveService


class ScalarResult:
    def __init__(self, value):
        self.value = value

    def scalar_one_or_none(self):
        return self.value


class FakeSession:
    def __init__(self, existing):
        self.existing = existing
        self.commits = 0

    async def execute(self, statement):
        return ScalarResult(self.existing)

    async def commit(self):
        self.commits += 1


@pytest.mark.asyncio
async def test_replay_of_same_draft_version_returns_existing_request():
    draft_id = uuid4()
    existing = SimpleNamespace(
        request_id=uuid4(),
        request_code="LR-EXISTING",
        draft_version=1,
        status="PENDING_MEDICAL_DOC_REVIEW",
    )
    session = FakeSession(existing)
    draft = LeaveDraft(
        draft_id=draft_id,
        employee_id="E101",
        leave_type="sick",
        start_date=date.today(),
        days=3,
        draft_version=1,
    )

    result = await LeaveService(session).submit_confirmed_draft(draft)

    assert result.already_committed
    assert result.request_code == "LR-EXISTING"
    assert session.commits == 0
