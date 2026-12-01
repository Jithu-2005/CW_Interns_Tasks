"""PostgreSQL conversation-session operations."""

from __future__ import annotations

from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import ConversationSession, Employee


class SessionNotFoundError(LookupError):
    pass


class SessionInactiveError(LookupError):
    pass


class EmployeeNotFoundError(LookupError):
    pass


class SessionService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(self, employee_id: str) -> ConversationSession:
        employee = await self.session.get(Employee, employee_id)
        if employee is None or not employee.is_active:
            raise EmployeeNotFoundError(employee_id)
        record = ConversationSession(
            session_id=uuid4(),
            employee_id=employee.employee_id,
            thread_id=f"thread-{uuid4()}",
            is_active=True,
        )
        self.session.add(record)
        await self.session.commit()
        await self.session.refresh(record)
        return record

    async def resolve(self, session_id: UUID) -> ConversationSession:
        record = await self.session.get(ConversationSession, session_id)
        if record is None:
            raise SessionNotFoundError(str(session_id))
        if not record.is_active:
            raise SessionInactiveError(str(session_id))
        return record
