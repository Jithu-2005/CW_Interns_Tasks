"""PostgreSQL access (psycopg 3 + a small connection pool).

Tables (created on start-up inside the configured schema)
  leave_requests : the system of record. UNIQUE(employee_id, leave_type, start_date) makes duplicate
                   prevention race-proof even if two requests slip past the friendly pre-check.
  sessions       : per-conversation state (employee_id, leave draft) as JSONB -> survives restarts.
  messages       : conversation history, keyed by session_id.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

SCHEMA_SQL = (
    """
    CREATE TABLE IF NOT EXISTS leave_requests (
        seq         BIGINT GENERATED ALWAYS AS IDENTITY,
        request_id  TEXT PRIMARY KEY,
        employee_id TEXT NOT NULL,
        leave_type  TEXT NOT NULL,
        start_date  DATE NOT NULL,
        days        INTEGER NOT NULL CHECK (days > 0),
        status      TEXT NOT NULL,
        created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
        UNIQUE (employee_id, leave_type, start_date)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_leave_employee ON leave_requests (employee_id, seq DESC)",
    """
    CREATE TABLE IF NOT EXISTS sessions (
        session_id TEXT PRIMARY KEY,
        state_json JSONB NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS messages (
        id         BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        session_id TEXT NOT NULL,
        role       TEXT NOT NULL,
        content    TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_messages_session ON messages (session_id, id)",
)


class Database:
    """Pooled PostgreSQL wrapper. Creates the schema and tables on start-up (idempotent)."""

    def __init__(self, url: str, *, schema: str = "public", pool_max: int = 10,
                 connect_timeout_s: float = 10.0, statement_timeout_ms: int = 10_000):
        """Open the pool and create any missing tables.

        Args:
            url: libpq URL, e.g. "postgresql://user:password@localhost:5432/hr_assistant".
            schema: PostgreSQL schema that holds the tables (tests use a throw-away one).
            pool_max: Maximum open connections.
            connect_timeout_s: How long to wait for a connection before failing.
            statement_timeout_ms: Server-side limit for any single statement, including lock waits.

        Raises:
            psycopg_pool.PoolTimeout: The server is unreachable or rejects the credentials.
            psycopg.Error: Schema creation failed (e.g. missing privileges).
        """
        self.schema = schema
        self._statement_timeout_ms = statement_timeout_ms
        self._pool = ConnectionPool(
            url,
            min_size=1,
            max_size=pool_max,
            timeout=connect_timeout_s,
            kwargs={"autocommit": True, "row_factory": dict_row},
            configure=self._configure,
            check=ConnectionPool.check_connection,  
            open=False,
        )
        try:
            self._pool.open(wait=True, timeout=connect_timeout_s)
            self._create_schema()
        except Exception:
            self._pool.close()
            raise

    def _configure(self, conn: psycopg.Connection) -> None:
        """Set search_path, statement timeout and UTC time zone on every new pooled connection."""
        conn.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(self.schema)))
        conn.execute("SELECT set_config('statement_timeout', %s, false)", (str(self._statement_timeout_ms),))
        conn.execute("SET TIME ZONE 'UTC'")

    def _create_schema(self) -> None:
        """Create schema and tables. An advisory lock stops two starting processes from racing."""
        with self.tx() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f"ddl:{self.schema}",))
            conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(self.schema)))
            for statement in SCHEMA_SQL:
                conn.execute(statement)

    @contextmanager
    def read(self) -> Iterator[psycopg.Connection]:
        """Borrow an autocommit connection for reads. Always returned to the pool, even on error."""
        with self._pool.connection() as conn:
            yield conn

    @contextmanager
    def tx(self) -> Iterator[psycopg.Connection]:
        """Write transaction: COMMIT on success, ROLLBACK on any exception."""
        with self._pool.connection() as conn, conn.transaction():
            yield conn

    def ping(self) -> None:
        """Run `SELECT 1` (used by /health).

        Raises:
            psycopg.Error | psycopg_pool.PoolTimeout: The database is not reachable.
        """
        with self._pool.connection(timeout=3) as conn:
            conn.execute("SELECT 1")

    def close(self) -> None:
        """Close every pooled connection. Safe to call more than once."""
        self._pool.close()