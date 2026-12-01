"""Create the application-owned HR schema and business tables."""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0001_hr_business_tables"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("CREATE SCHEMA IF NOT EXISTS hr")

    op.create_table(
        "employees",
        sa.Column("employee_id", sa.String(length=32), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("department", sa.String(length=120), nullable=False),
        sa.Column("is_active", sa.Boolean(), server_default=sa.true(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("CURRENT_TIMESTAMP"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("CURRENT_TIMESTAMP"), nullable=False),
        sa.PrimaryKeyConstraint("employee_id", name="pk_employees"),
        schema="hr",
    )
    op.create_table(
        "employee_leave_balances",
        sa.Column("employee_id", sa.String(length=32), nullable=False),
        sa.Column("leave_type", sa.String(length=16), nullable=False),
        sa.Column("opening_balance_days", sa.Integer(), nullable=False),
        sa.Column("available_days", sa.Integer(), nullable=False),
        sa.Column("reserved_days", sa.Integer(), server_default="0", nullable=False),
        sa.Column("used_days", sa.Integer(), server_default="0", nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("CURRENT_TIMESTAMP"), nullable=False),
        sa.CheckConstraint("leave_type IN ('annual', 'sick', 'casual')", name="ck_employee_leave_balances_leave_type"),
        sa.CheckConstraint("opening_balance_days >= 0", name="ck_employee_leave_balances_opening_nonnegative"),
        sa.CheckConstraint("available_days >= 0", name="ck_employee_leave_balances_available_nonnegative"),
        sa.CheckConstraint("reserved_days >= 0", name="ck_employee_leave_balances_reserved_nonnegative"),
        sa.CheckConstraint("used_days >= 0", name="ck_employee_leave_balances_used_nonnegative"),
        sa.CheckConstraint(
            "opening_balance_days = available_days + reserved_days + used_days",
            name="ck_employee_leave_balances_ledger_balance",
        ),
        sa.ForeignKeyConstraint(
            ["employee_id"], ["hr.employees.employee_id"],
            name="fk_employee_leave_balances_employee_id_employees", ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("employee_id", "leave_type", name="pk_employee_leave_balances"),
        schema="hr",
    )
    op.create_table(
        "conversation_sessions",
        sa.Column("session_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("employee_id", sa.String(length=32), nullable=False),
        sa.Column("thread_id", sa.String(length=100), nullable=False),
        sa.Column("is_active", sa.Boolean(), server_default=sa.true(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("CURRENT_TIMESTAMP"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("CURRENT_TIMESTAMP"), nullable=False),
        sa.ForeignKeyConstraint(
            ["employee_id"], ["hr.employees.employee_id"],
            name="fk_conversation_sessions_employee_id_employees", ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("session_id", name="pk_conversation_sessions"),
        sa.UniqueConstraint("thread_id", name="uq_conversation_sessions_thread_id"),
        schema="hr",
    )
    op.create_index(
        "ix_conversation_sessions_employee_active",
        "conversation_sessions", ["employee_id", "is_active"], schema="hr",
    )
    op.create_table(
        "leave_requests",
        sa.Column("request_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("request_code", sa.String(length=32), nullable=False),
        sa.Column("draft_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("employee_id", sa.String(length=32), nullable=False),
        sa.Column("leave_type", sa.String(length=16), nullable=False),
        sa.Column("start_date", sa.Date(), nullable=False),
        sa.Column("days", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=40), nullable=False),
        sa.Column("draft_version", sa.Integer(), nullable=False),
        sa.Column("idempotency_key", sa.String(length=100), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("CURRENT_TIMESTAMP"), nullable=False),
        sa.CheckConstraint("leave_type IN ('annual', 'sick', 'casual')", name="ck_leave_requests_leave_type"),
        sa.CheckConstraint("days > 0", name="ck_leave_requests_days_positive"),
        sa.CheckConstraint(
            "status IN ('SUBMITTED', 'PENDING_MEDICAL_DOC_REVIEW')", name="ck_leave_requests_status"
        ),
        sa.CheckConstraint("draft_version > 0", name="ck_leave_requests_draft_version_positive"),
        sa.ForeignKeyConstraint(
            ["employee_id"], ["hr.employees.employee_id"],
            name="fk_leave_requests_employee_id_employees", ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("request_id", name="pk_leave_requests"),
        sa.UniqueConstraint("request_code", name="uq_leave_requests_request_code"),
        sa.UniqueConstraint("draft_id", name="uq_leave_requests_draft_id"),
        sa.UniqueConstraint("idempotency_key", name="uq_leave_requests_idempotency_key"),
        sa.UniqueConstraint(
            "employee_id", "leave_type", "start_date", name="uq_leave_employee_type_date"
        ),
        sa.UniqueConstraint(
            "request_id", "employee_id", "leave_type", name="uq_leave_request_reservation_ref"
        ),
        schema="hr",
    )
    op.create_index(
        "ix_leave_requests_employee_status_created",
        "leave_requests", ["employee_id", "status", "created_at"], schema="hr",
    )
    op.create_table(
        "leave_balance_reservations",
        sa.Column("reservation_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("request_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("employee_id", sa.String(length=32), nullable=False),
        sa.Column("leave_type", sa.String(length=16), nullable=False),
        sa.Column("reserved_days", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=16), server_default="ACTIVE", nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("CURRENT_TIMESTAMP"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("CURRENT_TIMESTAMP"), nullable=False),
        sa.CheckConstraint("reserved_days > 0", name="ck_leave_balance_reservations_reserved_days_positive"),
        sa.CheckConstraint(
            "status IN ('ACTIVE', 'RELEASED', 'CONSUMED')", name="ck_leave_balance_reservations_status"
        ),
        sa.ForeignKeyConstraint(
            ["request_id", "employee_id", "leave_type"],
            ["hr.leave_requests.request_id", "hr.leave_requests.employee_id", "hr.leave_requests.leave_type"],
            name="fk_reservation_request_owner_type", ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["employee_id", "leave_type"],
            ["hr.employee_leave_balances.employee_id", "hr.employee_leave_balances.leave_type"],
            name="fk_reservation_balance_owner_type", ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("reservation_id", name="pk_leave_balance_reservations"),
        sa.UniqueConstraint("request_id", name="uq_leave_balance_reservations_request_id"),
        schema="hr",
    )
    op.create_index(
        "ix_leave_balance_reservations_employee_type_status",
        "leave_balance_reservations",
        ["employee_id", "leave_type", "status"],
        schema="hr",
    )


def downgrade() -> None:
    op.drop_index(
        "ix_leave_balance_reservations_employee_type_status",
        table_name="leave_balance_reservations",
        schema="hr",
    )
    op.drop_table("leave_balance_reservations", schema="hr")
    op.drop_index(
        "ix_leave_requests_employee_status_created", table_name="leave_requests", schema="hr"
    )
    op.drop_table("leave_requests", schema="hr")
    op.drop_index(
        "ix_conversation_sessions_employee_active", table_name="conversation_sessions", schema="hr"
    )
    op.drop_table("conversation_sessions", schema="hr")
    op.drop_table("employee_leave_balances", schema="hr")
    op.drop_table("employees", schema="hr")
