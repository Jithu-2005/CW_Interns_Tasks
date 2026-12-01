"""Idempotently seed employees and opening balances from the supplied fixture."""

import asyncio
import json
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.database.connection import Database
from app.database.models import Employee, EmployeeLeaveBalance


class BalanceSeed(BaseModel):
    model_config = ConfigDict(extra="forbid")

    annual: Annotated[int, Field(strict=True, ge=0)]
    sick: Annotated[int, Field(strict=True, ge=0)]
    casual: Annotated[int, Field(strict=True, ge=0)]


class EmployeeSeed(BaseModel):
    model_config = ConfigDict(extra="forbid")

    employee_id: Annotated[str, Field(min_length=1, max_length=32)]
    name: Annotated[str, Field(min_length=1, max_length=200)]
    department: Annotated[str, Field(min_length=1, max_length=120)]
    balances: BalanceSeed


def load_employee_fixture(path: Path) -> list[EmployeeSeed]:
    """Read and validate the source JSON without changing it."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Employee fixture must contain a JSON array")
    return [EmployeeSeed.model_validate(record) for record in payload]


async def seed_employees(
    session: AsyncSession, employees: list[EmployeeSeed]
) -> tuple[int, int]:
    """Insert fixture employees and balances, preserving any existing ledger state."""

    if not employees:
        raise ValueError("Employee fixture is empty")
    employee_ids = [employee.employee_id for employee in employees]
    if len(employee_ids) != len(set(employee_ids)):
        raise ValueError("Employee fixture contains duplicate employee IDs")

    employee_values = [
        {
            "employee_id": employee.employee_id,
            "name": employee.name,
            "department": employee.department,
        }
        for employee in employees
    ]
    employee_insert = pg_insert(Employee).values(employee_values)
    employee_result = await session.execute(
        employee_insert.on_conflict_do_update(
            index_elements=[Employee.employee_id],
            set_={
                "name": employee_insert.excluded.name,
                "department": employee_insert.excluded.department,
            },
        )
    )

    balance_values = [
        {
            "employee_id": employee.employee_id,
            "leave_type": leave_type,
            "opening_balance_days": days,
            "available_days": days,
            "reserved_days": 0,
            "used_days": 0,
        }
        for employee in employees
        for leave_type, days in employee.balances.model_dump().items()
    ]
    balance_insert = pg_insert(EmployeeLeaveBalance).values(balance_values)
    balance_result = await session.execute(
        balance_insert.on_conflict_do_nothing(
            index_elements=[
                EmployeeLeaveBalance.employee_id,
                EmployeeLeaveBalance.leave_type,
            ]
        )
    )
    return employee_result.rowcount or 0, balance_result.rowcount or 0


async def run_seed() -> None:
    project_root = Path(__file__).resolve().parents[1]
    employees = load_employee_fixture(project_root / "task_data" / "employees.json")
    database = Database(Settings())
    try:
        async with database.session_factory() as session:
            async with session.begin():
                employee_count, balance_count = await seed_employees(session, employees)
        print(f"Employee seed completed: {employee_count} employee rows, {balance_count} balance rows affected.")
    finally:
        await database.dispose()


def main() -> None:
    asyncio.run(run_seed())


if __name__ == "__main__":
    main()
