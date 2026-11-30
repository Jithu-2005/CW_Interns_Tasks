"""Per-session state and chat history (tables `sessions`, `messages`). This is the chat checkpoint store."""
from __future__ import annotations

from typing import Optional

from psycopg.types.json import Jsonb

from app.agent.models import SessionState
from app.storage.db import Database


class SessionRepository:
    """Every row is keyed by session_id - that key IS the isolation boundary."""

    def __init__(self, db: Database):
        """Keep a handle to the pooled database."""
        self.db = db

    def load(self, session_id: str) -> Optional[SessionState]:
        """Restore a session's state (employee_id, leave draft, last request) or None if new."""
        with self.db.read() as conn:
            row = conn.execute("SELECT state_json FROM sessions WHERE session_id=%s", (session_id,)).fetchone()
        return SessionState.from_dict(row["state_json"]) if row else None

    def save(self, state: SessionState) -> None:
        """Upsert the session state (survives restarts)."""
        with self.db.tx() as conn:
            conn.execute(
                "INSERT INTO sessions (session_id, state_json) VALUES (%s,%s) "
                "ON CONFLICT (session_id) DO UPDATE SET state_json = EXCLUDED.state_json, updated_at = now()",
                (state.session_id, Jsonb(state.to_dict())),
            )

    def append_message(self, session_id: str, role: str, content: str) -> None:
        """Append one chat message ('user' | 'assistant') to the session history."""
        with self.db.tx() as conn:
            conn.execute("INSERT INTO messages (session_id, role, content) VALUES (%s,%s,%s)",
                         (session_id, role, content))

    def recent_messages(self, session_id: str, limit: int, *, with_timestamps: bool = False) -> list[dict]:
        """Last `limit` messages of a session, oldest first.

        Args:
            session_id: Conversation key.
            limit: Max messages returned.
            with_timestamps: Include `created_at` (used by the history API; the planner does not need it).

        Returns:
            [{"role": ..., "content": ...(, "created_at": ...)}]. Empty for an unknown session.
        """
        with self.db.read() as conn:
            rows = conn.execute(
                "SELECT role, content, created_at FROM messages WHERE session_id=%s ORDER BY id DESC LIMIT %s",
                (session_id, limit)).fetchall()
        out = []
        for r in reversed(rows):
            item = {"role": r["role"], "content": r["content"]}
            if with_timestamps:
                item["created_at"] = r["created_at"].isoformat(timespec="seconds")
            out.append(item)
        return out

    def list_sessions(self, limit: int = 30) -> list[dict]:
        """List recent conversations, newest updated first, with first user-message preview.

        Args:
            limit: Maximum number of sessions to return.

        Returns:
            [{"session_id", "employee_id", "draft_status", "preview", "updated_at"}].
        """
        with self.db.read() as conn:
            rows = conn.execute(
                """
                SELECT s.session_id,
                       s.state_json,
                       s.updated_at,
                       (
                           SELECT m.content
                           FROM messages m
                           WHERE m.session_id = s.session_id AND m.role = 'user' AND m.content <> ''
                           ORDER BY m.id ASC
                           LIMIT 1
                       ) AS first_message
                FROM sessions s
                WHERE EXISTS (SELECT 1 FROM messages m WHERE m.session_id = s.session_id)
                ORDER BY s.updated_at DESC
                LIMIT %s
                """,
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            state = SessionState.from_dict(r["state_json"])
            raw_preview = " ".join((r["first_message"] or "").split())
            preview = (raw_preview[:40].rstrip() + "...") if len(raw_preview) > 40 else (raw_preview or "New conversation")
            out.append({
                "session_id": r["session_id"],
                "employee_id": state.employee_id,
                "draft_status": state.draft_status,
                "preview": preview,
                "updated_at": r["updated_at"].isoformat(timespec="seconds"),
            })
        return out