"""Schema and seed behavior tests against the dedicated PostgreSQL database."""

from datetime import date
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import inspect, select, update
from sqlalchemy.exc import IntegrityError

from app.database.models import (
    ConversationSession,
    Employee,
    EmployeeLeaveBalance,
    LeaveBalanceReservation,
    LeaveRequest,
)
from scripts.seed_employees import load_employee_fixture, seed_employees

pytestmark = pytest.mark.asyncio


async def test_migration_creates_five_hr_business_tables(db_session) -> None:
    connection = await db_session.connection()
    table_names = await connection.run_sync(
        lambda sync_connection: set(inspect(sync_connection).get_table_names(schema="hr"))
    )

    assert {
        "employees",
        "employee_leave_balances",
        "conversation_sessions",
        "leave_requests",
        "leave_balance_reservations",
    }.issubset(table_names)


async def test_seed_matches_fixture_and_rerun_preserves_balance_changes(db_session) -> None:
    fixture_path = Path(__file__).resolve().parents[2] / "task_data" / "employees.json"
    employees = load_employee_fixture(fixture_path)
    _, initial_balance_inserts = await seed_employees(db_session, employees)

    ids = [employee.employee_id for employee in employees]
    rows = (
        await db_session.execute(
            select(Employee.employee_id, Employee.name, Employee.department).where(
                Employee.employee_id.in_(ids)
            )
        )
    ).all()
    assert {row.employee_id for row in rows} == set(ids)
    assert len(rows) == len(employees)
    assert {(row.employee_id, row.name, row.department) for row in rows} == {
        (employee.employee_id, employee.name, employee.department) for employee in employees
    }

    balances = (
        await db_session.execute(
            select(EmployeeLeaveBalance).where(EmployeeLeaveBalance.employee_id.in_(ids))
        )
    ).scalars().all()
    assert len(balances) == len(employees) * 3
    fixture_balances = {
        (employee.employee_id, leave_type): days
        for employee in employees
        for leave_type, days in employee.balances.model_dump().items()
    }
    assert {
        (row.employee_id, row.leave_type): row.opening_balance_days for row in balances
    } == fixture_balances
    if initial_balance_inserts == len(employees) * 3:
        assert all(
            row.available_days == row.opening_balance_days
            and row.reserved_days == 0
            and row.used_days == 0
            for row in balances
        )
    balance_snapshot = {
        (row.employee_id, row.leave_type): (
            row.opening_balance_days,
            row.available_days,
            row.reserved_days,
            row.used_days,
        )
        for row in balances
    }

    # Simulate a balance changed by an application transaction while maintaining
    # the ledger equation. Re-seeding must leave that operational state intact.
    target = next(row for row in balances if row.employee_id == ids[0] and row.leave_type == "annual")
    changed_available = target.available_days
    changed_reserved = target.reserved_days
    if target.available_days > 0:
        changed_available = target.available_days - 1
        changed_reserved = target.reserved_days + 1
    await db_session.execute(
        update(EmployeeLeaveBalance)
        .where(
            EmployeeLeaveBalance.employee_id == target.employee_id,
            EmployeeLeaveBalance.leave_type == target.leave_type,
        )
        .values(available_days=changed_available, reserved_days=changed_reserved)
    )
    await db_session.flush()

    await seed_employees(db_session, employees)
    after_rerun = await db_session.get(
        EmployeeLeaveBalance, (target.employee_id, target.leave_type)
    )
    assert after_rerun is not None
    assert after_rerun.available_days == changed_available
    assert after_rerun.reserved_days == changed_reserved
    for row in balances:
        expected = balance_snapshot[(row.employee_id, row.leave_type)]
        if row.employee_id == target.employee_id and row.leave_type == target.leave_type:
            expected = (
                expected[0],
                changed_available,
                changed_reserved,
                expected[3],
            )
        persisted = await db_session.get(EmployeeLeaveBalance, (row.employee_id, row.leave_type))
        assert persisted is not None
        assert (
            persisted.opening_balance_days,
            persisted.available_days,
            persisted.reserved_days,
            persisted.used_days,
        ) == expected


async def test_postgres_rejects_negative_balance(db_session) -> None:
    fixture_path = Path(__file__).resolve().parents[2] / "task_data" / "employees.json"
    employees = load_employee_fixture(fixture_path)
    await seed_employees(db_session, employees)
    target_id = employees[0].employee_id

    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            await db_session.execute(
                update(EmployeeLeaveBalance)
                .where(
                    EmployeeLeaveBalance.employee_id == target_id,
                    EmployeeLeaveBalance.leave_type == "annual",
                )
                .values(available_days=-1)
            )


async def test_postgres_enforces_employee_foreign_key(db_session) -> None:
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(
                ConversationSession(
                    session_id=uuid4(),
                    employee_id="MISSING_EMPLOYEE",
                    thread_id="missing-employee-test-thread",
                )
            )
            await db_session.flush()


async def test_postgres_enforces_duplicate_leave_request_constraint(db_session) -> None:
    fixture_path = Path(__file__).resolve().parents[2] / "task_data" / "employees.json"
    employees = load_employee_fixture(fixture_path)
    await seed_employees(db_session, employees)

    def make_request(request_code: str) -> LeaveRequest:
        return LeaveRequest(
            request_id=uuid4(),
            request_code=request_code,
            draft_id=uuid4(),
            employee_id=employees[0].employee_id,
            leave_type="annual",
            start_date=date(2099, 1, 2),
            days=1,
            status="SUBMITTED",
            draft_version=1,
            idempotency_key=f"{request_code}-idempotency",
        )

    db_session.add(make_request("IT-DUPLICATE-1"))
    await db_session.flush()
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(make_request("IT-DUPLICATE-2"))
            await db_session.flush()


async def test_postgres_reservation_request_and_balance_relationships(db_session) -> None:
    fixture_path = Path(__file__).resolve().parents[2] / "task_data" / "employees.json"
    employees = load_employee_fixture(fixture_path)
    await seed_employees(db_session, employees)

    employee_id = employees[0].employee_id
    request = LeaveRequest(
        request_id=uuid4(),
        request_code="IT-RELATIONSHIP-1",
        draft_id=uuid4(),
        employee_id=employee_id,
        leave_type="annual",
        start_date=date(2099, 2, 3),
        days=1,
        status="SUBMITTED",
        draft_version=1,
        idempotency_key="IT-RELATIONSHIP-1-idempotency",
    )
    db_session.add(request)
    await db_session.flush()
    reservation = LeaveBalanceReservation(
        reservation_id=uuid4(),
        request_id=request.request_id,
        employee_id=employee_id,
        leave_type="annual",
        reserved_days=1,
    )
    db_session.add(reservation)
    await db_session.flush()
    await db_session.refresh(reservation, attribute_names=["request", "balance"])

    assert reservation.request.request_id == request.request_id
    assert reservation.balance.employee_id == employee_id
    assert reservation.balance.leave_type == "annual"
