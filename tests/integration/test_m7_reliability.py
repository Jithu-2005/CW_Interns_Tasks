"""PostgreSQL-backed M7 restart, isolation, and thread-lock reliability tests."""

import asyncio
from contextlib import asynccontextmanager
from datetime import date
from uuid import uuid4

import pytest
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.database.models import (
    ConversationSession,
    Employee,
    EmployeeLeaveBalance,
    LeaveBalanceReservation,
    LeaveRequest,
)
from app.services.graph_service import (
    ConcurrentThreadError,
    GraphService,
)
from sqlalchemy.exc import IntegrityError

pytestmark = pytest.mark.asyncio


class FakeRAG:
    def answer(self, message: str) -> dict[str, object]:
        return {
            "status": "generation_unavailable",
            "assistant_message": "Answer generation is unavailable.",
            "citations": [],
        }


class AuditDatabase:
    def __init__(self, url):
        self.engine = create_async_engine(url, pool_pre_ping=True)
        self.session_factory = async_sessionmaker(
            self.engine,
            expire_on_commit=False,
            autoflush=False,
        )

    @asynccontextmanager
    async def session(self):
        async with self.session_factory() as session:
            yield session

    async def dispose(self):
        await self.engine.dispose()


async def _seed_employee(session, employee_id: str, sick: int = 8):
    employee = Employee(
        employee_id=employee_id,
        name=f"Audit {employee_id}",
        department="Audit",
        is_active=True,
    )
    session.add(employee)
    session.add(
        EmployeeLeaveBalance(
            employee_id=employee_id,
            leave_type="sick",
            opening_balance_days=sick,
            available_days=sick,
            reserved_days=0,
            used_days=0,
        )
    )
    session.add(
        EmployeeLeaveBalance(
            employee_id=employee_id,
            leave_type="annual",
            opening_balance_days=14,
            available_days=14,
            reserved_days=0,
            used_days=0,
        )
    )
    session.add(
        EmployeeLeaveBalance(
            employee_id=employee_id,
            leave_type="casual",
            opening_balance_days=4,
            available_days=4,
            reserved_days=0,
            used_days=0,
        )
    )
    await session.commit()


async def _cleanup(database, employee_ids: list[str]):
    async with database.session() as session:
        for employee_id in employee_ids:
            await session.execute(
                delete(LeaveBalanceReservation).where(
                    LeaveBalanceReservation.employee_id == employee_id
                )
            )
            await session.execute(
                delete(LeaveRequest).where(
                    LeaveRequest.employee_id == employee_id
                )
            )
            await session.execute(
                delete(ConversationSession).where(
                    ConversationSession.employee_id == employee_id
                )
            )
            await session.execute(
                delete(EmployeeLeaveBalance).where(
                    EmployeeLeaveBalance.employee_id == employee_id
                )
            )
            await session.execute(
                delete(Employee).where(
                    Employee.employee_id == employee_id
                )
            )
        await session.commit()


async def test_restart_confirm_cancel_and_modify_reliability(test_database_url):
    employee_ids = [
        "AUDIT-M7-CONFIRM",
        "AUDIT-M7-CANCEL",
        "AUDIT-M7-MODIFY",
        "AUDIT-M7-REPLACE",
    ]
    database = AuditDatabase(test_database_url)
    try:
        async with database.session() as seed:
            for employee_id in employee_ids:
                await _seed_employee(seed, employee_id)

        confirm_id = "thread-m7-confirm-" + uuid4().hex
        confirm_graph = GraphService(database=database, rag=FakeRAG())
        await confirm_graph.initialize()
        first = await confirm_graph.invoke(
            session_id=uuid4(),
            thread_id=confirm_id,
            employee_id=employee_ids[0],
            message="Apply for 3 days sick leave starting 2099-01-10",
        )
        assert first["status"] == "awaiting_user_input"
        assert first["pending_action"] is not None
        await confirm_graph.close()

        restart_graph = GraphService(database=database, rag=FakeRAG())
        await restart_graph.initialize()
        resumed = await restart_graph.invoke(
            session_id=uuid4(),
            thread_id=confirm_id,
            employee_id=employee_ids[0],
            message="confirm",
        )
        assert resumed["status"] == "completed"

        async with database.session() as check:
            request = (
                await check.execute(
                    select(LeaveRequest).where(
                        LeaveRequest.employee_id == employee_ids[0]
                    )
                )
            ).scalar_one()
            reservation = (
                await check.execute(
                    select(LeaveBalanceReservation).where(
                        LeaveBalanceReservation.employee_id == employee_ids[0]
                    )
                )
            ).scalar_one()
            balance = await check.get(
                EmployeeLeaveBalance,
                (employee_ids[0], "sick"),
            )
        assert request.status == "PENDING_MEDICAL_DOC_REVIEW"
        assert reservation.reserved_days == 3
        assert balance.available_days == 5
        assert balance.reserved_days == 3
        await restart_graph.close()

        cancel_id = "thread-m7-cancel-" + uuid4().hex
        cancel_graph = GraphService(database=database, rag=FakeRAG())
        await cancel_graph.initialize()
        await cancel_graph.invoke(
            session_id=uuid4(),
            thread_id=cancel_id,
            employee_id=employee_ids[1],
            message="Apply for 2 days sick leave starting 2099-02-10",
        )
        cancelled = await cancel_graph.invoke(
            session_id=uuid4(),
            thread_id=cancel_id,
            employee_id=employee_ids[1],
            message="cancel",
        )
        assert cancelled["status"] == "cancelled"
        async with database.session() as check:
            request_count = (
                await check.execute(
                    select(LeaveRequest.request_id).where(
                        LeaveRequest.employee_id == employee_ids[1]
                    )
                )
            ).all()
            reservation_count = (
                await check.execute(
                    select(LeaveBalanceReservation.reservation_id).where(
                        LeaveBalanceReservation.employee_id == employee_ids[1]
                    )
                )
            ).all()
        assert request_count == []
        assert reservation_count == []
        await cancel_graph.close()

        modify_id = "thread-m7-modify-" + uuid4().hex
        modify_graph = GraphService(database=database, rag=FakeRAG())
        await modify_graph.initialize()
        await modify_graph.invoke(
            session_id=uuid4(),
            thread_id=modify_id,
            employee_id=employee_ids[2],
            message="Apply for 3 days sick leave starting 2099-03-10",
        )
        modified = await modify_graph.invoke(
            session_id=uuid4(),
            thread_id=modify_id,
            employee_id=employee_ids[2],
            message="make it 2 days",
        )
        assert modified["status"] == "awaiting_user_input"
        assert modified["pending_action"]["draft_version"] == 2
        assert modified["pending_action"]["days"] == 2
        assert modified["pending_action"]["status"] == "SUBMITTED"
        confirmed = await modify_graph.invoke(
            session_id=uuid4(),
            thread_id=modify_id,
            employee_id=employee_ids[2],
            message="confirm",
        )
        assert confirmed["status"] == "completed"
        assert confirmed["pending_action"] is None
        async with database.session() as check:
            request = (
                await check.execute(
                    select(LeaveRequest).where(
                        LeaveRequest.employee_id == employee_ids[2]
                    )
                )
            ).scalar_one()
        assert request.draft_version == 2
        assert request.days == 2
        assert request.status == "SUBMITTED"
        await modify_graph.close()

        replace_id = "thread-m7-replace-" + uuid4().hex
        replace_graph = GraphService(database=database, rag=FakeRAG())
        await replace_graph.initialize()
        initial = await replace_graph.invoke(
            session_id=uuid4(),
            thread_id=replace_id,
            employee_id=employee_ids[3],
            message="Apply for 3 days sick leave starting 2099-04-10",
        )
        assert initial["pending_action"]["draft_version"] == 1
        rejected = await replace_graph.invoke(
            session_id=uuid4(),
            thread_id=replace_id,
            employee_id=employee_ids[3],
            message="Applying for 50 days of casual leave",
        )
        assert rejected["status"] == "validation_failed"
        assert rejected["pending_action"] is None
        assert "exceed" in rejected["assistant_message"].lower()
        assert "casual" in rejected["assistant_message"].lower()
        async with database.session() as check:
            requests = (
                await check.execute(
                    select(LeaveRequest).where(
                        LeaveRequest.employee_id == employee_ids[3]
                    )
                )
            ).scalars().all()
        assert requests == []
        await replace_graph.close()
    finally:
        await _cleanup(database, employee_ids)
        await database.dispose()


@pytest.mark.asyncio
async def test_concurrent_balance_reservation_only_commits_one(test_database_url):
    from app.services.leave_service import (
        LeaveDraft,
        LeaveService,
        DuplicateLeaveError,
    )

    employee_id = "AUDIT-M7-CONCURRENT"
    database = AuditDatabase(test_database_url)
    try:
        async with database.session() as seed:
            await _seed_employee(seed, employee_id)

        first_draft = LeaveDraft(
            draft_id=uuid4(),
            employee_id=employee_id,
            leave_type="casual",
            start_date=date(2099, 5, 10),
            days=2,
            draft_version=1,
        )
        second_draft = LeaveDraft(
            draft_id=uuid4(),
            employee_id=employee_id,
            leave_type="casual",
            start_date=date(2099, 5, 10),
            days=1,
            draft_version=1,
        )

        async def submit(draft):
            async with database.session() as session:
                return await LeaveService(session).submit_confirmed_draft(draft)

        outcomes = await asyncio.gather(
            submit(first_draft),
            submit(second_draft),
            return_exceptions=True,
        )
        successes = [
            outcome for outcome in outcomes
            if not isinstance(outcome, BaseException)
        ]
        failures = [
            outcome for outcome in outcomes
            if isinstance(outcome, DuplicateLeaveError)
        ]
        assert len(successes) == 1, [type(outcome).__name__ for outcome in outcomes]
        assert len(failures) == 1

        async with database.session() as check:
            balance = await check.get(
                EmployeeLeaveBalance,
                (employee_id, "casual"),
            )
            reservations = (
                await check.execute(
                    select(LeaveBalanceReservation).where(
                        LeaveBalanceReservation.employee_id == employee_id
                    )
                )
            ).scalars().all()
        assert len(reservations) == 1
        assert balance.available_days + balance.reserved_days == 4
        assert reservations[0].reserved_days == balance.reserved_days
    finally:
        await _cleanup(database, [employee_id])
        await database.dispose()


@pytest.mark.asyncio
async def test_duplicate_and_replay_protection(test_database_url):
    from app.services.leave_service import LeaveDraft, LeaveService, DuplicateLeaveError

    employee_id = "AUDIT-M7-DUPLICATE"
    database = AuditDatabase(test_database_url)
    try:
        async with database.session() as seed:
            await _seed_employee(seed, employee_id)

        draft = LeaveDraft(
            draft_id=uuid4(),
            employee_id=employee_id,
            leave_type="casual",
            start_date=date(2099, 4, 10),
            days=2,
            draft_version=1,
        )
        async with database.session() as session:
            first = await LeaveService(session).submit_confirmed_draft(draft)
            replay = await LeaveService(session).submit_confirmed_draft(draft)
        assert first.already_committed is False
        assert replay.already_committed is True
        assert replay.request_id == first.request_id

        async with database.session() as session:
            duplicate = LeaveDraft(
                draft_id=uuid4(),
                employee_id=employee_id,
                leave_type="casual",
                start_date=draft.start_date,
                days=1,
                draft_version=1,
            )
            with pytest.raises(DuplicateLeaveError):
                await LeaveService(session).submit_confirmed_draft(duplicate)
    finally:
        await _cleanup(database, [employee_id])
        await database.dispose()


async def test_concurrency_isolation_and_advisory_lock_release(test_database_url):
    employee_ids = ["AUDIT-M7-LOCK", "AUDIT-M7-OTHER"]
    database = AuditDatabase(test_database_url)
    try:
        async with database.session() as seed:
            for employee_id in employee_ids:
                await _seed_employee(seed, employee_id)

        thread_id = "thread-m7-lock-" + uuid4().hex
        graph = GraphService(database=database, rag=FakeRAG())
        await graph.initialize()

        async with database.session() as lock_session:
            async with lock_session.begin():
                lock = await lock_session.execute(
                    text(
                        "SELECT pg_try_advisory_xact_lock("
                        "hashtext(:thread_id)) AS acquired"
                    ),
                    {"thread_id": thread_id},
                )
                assert lock.scalar_one()
                with pytest.raises(ConcurrentThreadError):
                    await graph.invoke(
                        session_id=uuid4(),
                        thread_id=thread_id,
                        employee_id=employee_ids[0],
                        message="Check my leave balance",
                    )

        released = await graph.invoke(
            session_id=uuid4(),
            thread_id=thread_id,
            employee_id=employee_ids[0],
            message="Check my leave balance",
        )
        assert released["status"] == "completed"

        other_thread = "thread-m7-isolated-" + uuid4().hex
        isolated = await graph.invoke(
            session_id=uuid4(),
            thread_id=other_thread,
            employee_id=employee_ids[1],
            message="Check my leave balance",
        )
        assert isolated["status"] == "completed"
        assert "sick=8" in isolated["assistant_message"]

        state = await graph.graph.aget_state(
            {"configurable": {"thread_id": other_thread}}
        )
        assert state is not None
        await graph.close()
    finally:
        await _cleanup(database, employee_ids)
        await database.dispose()
