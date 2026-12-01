"""PostgreSQL metadata and migration checks without a live database."""

import importlib.util
from io import StringIO
from pathlib import Path

from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

from app.database.base import Base
from app.database import models  # noqa: F401 - register all model metadata


EXPECTED_TABLES = {
    "hr.employees",
    "hr.employee_leave_balances",
    "hr.conversation_sessions",
    "hr.leave_requests",
    "hr.leave_balance_reservations",
}


def test_hr_metadata_contains_exactly_the_five_business_tables() -> None:
    assert set(Base.metadata.tables) == EXPECTED_TABLES


def test_business_table_ddl_compiles_for_postgresql() -> None:
    dialect = postgresql.dialect()

    for table in Base.metadata.sorted_tables:
        ddl = str(CreateTable(table).compile(dialect=dialect))
        assert f"CREATE TABLE {table.schema}.{table.name}" in ddl
        assert "SERIAL" not in ddl


def test_leave_constraints_include_duplicate_balance_and_confirmation_guards() -> None:
    request_constraints = {
        constraint.name for constraint in Base.metadata.tables["hr.leave_requests"].constraints
    }
    balance_constraints = {
        constraint.name
        for constraint in Base.metadata.tables["hr.employee_leave_balances"].constraints
    }
    assert "uq_leave_employee_type_date" in request_constraints
    assert "ck_leave_requests_days_positive" in request_constraints
    assert "ck_employee_leave_balances_ledger_balance" in balance_constraints
    reservation_constraints = {
        constraint.name
        for constraint in Base.metadata.tables["hr.leave_balance_reservations"].constraints
    }
    assert "uq_leave_balance_reservations_request_id" in reservation_constraints


def test_initial_migration_emits_postgresql_hr_schema_without_checkpoint_tables() -> None:
    migration_path = (
        Path(__file__).resolve().parents[1]
        / "alembic"
        / "versions"
        / "0001_hr_business_tables.py"
    )
    spec = importlib.util.spec_from_file_location("hr_initial_migration", migration_path)
    assert spec is not None and spec.loader is not None
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)

    output = StringIO()
    context = MigrationContext.configure(
        dialect_name="postgresql",
        opts={"as_sql": True, "output_buffer": output},
    )
    with Operations.context(context):
        migration.upgrade()

    sql = output.getvalue()
    assert "CREATE SCHEMA IF NOT EXISTS hr" in sql
    for table_name in (table.split(".", 1)[1] for table in EXPECTED_TABLES):
        assert f"CREATE TABLE hr.{table_name}" in sql
    assert "alembic_checkpoint" not in sql
    assert "leave_requests_employee_id_leave_type_start_date" not in sql
    assert "uq_leave_employee_type_date" in sql
