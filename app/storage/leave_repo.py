"""SQL for the `leave_requests` table. No business logic: rules live in domain/rules.py."""
from __future__ import annotations

import uuid
from datetime import date
from typing import Optional

import psycopg

from app.domain.models import ACTIVE_STATUSES, LeaveRecord


class DuplicateLeaveError(Exception):
    """The UNIQUE(employee_id, leave_type, start_date) constraint rejected an insert."""


def _row_to_record(row: dict) -> LeaveRecord:
    """Convert a database row to the domain record (timestamp -> ISO 8601 string)."""
    return LeaveRecord(
        request_id=row["request_id"], employee_id=row["employee_id"], leave_type=row["leave_type"],
        start_date=row["start_date"], days=row["days"], status=row["status"],
        created_at=row["created_at"].isoformat(timespec="seconds"),
    )


class LeaveRepository:
    """Pure SQL. Every method receives the connection so the caller controls the transaction."""

    def lock_employee(self, conn: psycopg.Connection, employee_id: str) -> None:
        """Serialise writers for one employee until the current transaction ends.

        PostgreSQL's default isolation (READ COMMITTED) would let two concurrent transactions both
        see the same remaining balance and both insert. This advisory lock prevents that.
        Must be called inside a transaction.
        """
        conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f"leave:{employee_id.upper()}",))

    def insert(self, conn: psycopg.Connection, *, employee_id: str, leave_type: str,
               start_date: date, days: int, status: str) -> LeaveRecord:
        """Insert a new request with a generated 'LR-XXXXXXXX' ID.

        Uses ON CONFLICT DO NOTHING so a duplicate does not leave the transaction in an aborted state.

        Raises:
            DuplicateLeaveError: If the same (employee, type, start_date) already exists.
        """
        request_id = "LR-" + uuid.uuid4().hex[:8].upper()
        row = conn.execute(
            "INSERT INTO leave_requests (request_id, employee_id, leave_type, start_date, days, status) "
            "VALUES (%s,%s,%s,%s,%s,%s) "
            "ON CONFLICT (employee_id, leave_type, start_date) DO NOTHING RETURNING *",
            (request_id, employee_id, leave_type, start_date, days, status),
        ).fetchone()
        if row is None:
            raise DuplicateLeaveError(f"{employee_id} {leave_type} {start_date}")
        return _row_to_record(row)

    def committed_days(self, conn: psycopg.Connection, employee_id: str, leave_type: str) -> int:
        """Total days in active (SUBMITTED / PENDING_MEDICAL_DOC_REVIEW) requests of one type."""
        row = conn.execute(
            "SELECT COALESCE(SUM(days),0) AS d FROM leave_requests "
            "WHERE employee_id=%s AND leave_type=%s AND status = ANY(%s)",
            (employee_id, leave_type, list(ACTIVE_STATUSES)),
        ).fetchone()
        return int(row["d"])

    def exists(self, conn: psycopg.Connection, employee_id: str, leave_type: str, start_date: date) -> bool:
        """True if a request with this (employee, type, start_date) is already stored."""
        return conn.execute(
            "SELECT 1 FROM leave_requests WHERE employee_id=%s AND leave_type=%s AND start_date=%s",
            (employee_id, leave_type, start_date),
        ).fetchone() is not None

    def get(self, conn: psycopg.Connection, request_id: str) -> Optional[LeaveRecord]:
        """One request by ID (case-insensitive), or None."""
        row = conn.execute("SELECT * FROM leave_requests WHERE request_id=%s",
                           (request_id.strip().upper(),)).fetchone()
        return _row_to_record(row) if row else None

    def list_for_employee(self, conn: psycopg.Connection, employee_id: str, limit: int = 5) -> list[LeaveRecord]:
        """Up to `limit` requests of an employee, newest first."""
        rows = conn.execute(
            "SELECT * FROM leave_requests WHERE employee_id=%s ORDER BY seq DESC LIMIT %s",
            (employee_id, limit),
        ).fetchall()
        return [_row_to_record(r) for r in rows]
