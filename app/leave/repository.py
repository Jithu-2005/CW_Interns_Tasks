'''PostgreSQL persistence for leave requests, sessions, transcripts and summaries.'''

from __future__ import annotations
import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from sqlalchemy import (create_engine, func, select, text, update)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
from app.leave.models import (Base, LeaveRequestModel, ChatSessionModel, ChatMessageModel, ChatSummaryModel)

class DuplicateLeaveError(Exception):
    pass

class InsufficientBalanceError(Exception):
    def __init__(self, available: int) -> None:
        super().__init__(f'only {available} day(s) available')
        self.available = available


@dataclass(frozen=True)
class LeaveRecord:
    request_id: 'str'
    employee_id: 'str'
    leave_type: 'str'
    start_date: 'str'
    days: 'int'
    status: 'str'
    created_at: 'str'

def _row_to_record(r: LeaveRequestModel) -> LeaveRecord:
    created = r.created_at.isoformat() if r.created_at else ''
    return LeaveRecord(r.request_id, r.employee_id, r.leave_type, r.start_date, r.days, r.status, created)

class Database:
    def __init__(self, database_url: str) -> None:
        if not database_url.startswith(('postgresql://', 'postgresql+psycopg://')):
            raise ValueError('DATABASE_URL must point to PostgreSQL (postgresql+psycopg://...)')
        self.engine = create_engine(database_url, pool_pre_ping=True, pool_size=5, max_overflow=10)
        self.Session = sessionmaker(bind=self.engine, expire_on_commit=False)

    def initialize(self) -> None:
        '''Development convenience. Production deployments should run `alembic upgrade head`.'''

        Base.metadata.create_all(self.engine)

    def close(self) -> None:
        self.engine.dispose()


class LeaveRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def committed_days(self, employee_id: str, leave_type: str) -> int:
        with self.db.Session() as s:
            n = s.scalar(select(func.coalesce(func.sum(LeaveRequestModel.days), 0)).where(LeaveRequestModel.employee_id == employee_id, LeaveRequestModel.leave_type == leave_type))
            return int(n or 0)

    def duplicate_exists(self, employee_id: str, leave_type: str, start_date: str) -> bool:
        with self.db.Session() as s:
            return s.scalar(select(LeaveRequestModel.id).where(LeaveRequestModel.employee_id == employee_id, LeaveRequestModel.leave_type == leave_type, LeaveRequestModel.start_date == start_date).limit(1)) is not None

    def create(self, employee_id: str, leave_type: str, start_date: str, days: int, status: str, base_balance: int) -> LeaveRecord:
        '''Recheck balance and duplicate key under a transaction before inserting.'''

        try:
            with self.db.Session.begin() as s:
                lock_key = f'{employee_id}:{leave_type}'
                s.execute(text('SELECT pg_advisory_xact_lock(hashtext(:key))'), {'key': lock_key})
                used = s.scalar(select(func.coalesce(func.sum(LeaveRequestModel.days), 0)).where(LeaveRequestModel.employee_id == employee_id, LeaveRequestModel.leave_type == leave_type)) or 0
                available = int(base_balance) - int(used)
                if days > available:
                    raise InsufficientBalanceError(max(available, 0))
                duplicate = s.scalar(select(LeaveRequestModel.id).where(LeaveRequestModel.employee_id == employee_id, LeaveRequestModel.leave_type == leave_type, LeaveRequestModel.start_date == start_date).limit(1))
                if duplicate is not None:
                    raise DuplicateLeaveError()
                row = LeaveRequestModel(request_id=f'TEMP-{uuid.uuid4()}', employee_id=employee_id, leave_type=leave_type, start_date=start_date, days=days, status=status)
                s.add(row)
                s.flush()
                row.request_id = f'LR-{1000 + row.id}'
                s.flush()
                result = _row_to_record(row)
        except IntegrityError as exc:
            raise DuplicateLeaveError() from exc
        return result

    def get(self, request_id: str) -> LeaveRecord | None:
        with self.db.Session() as s:
            row = s.scalar(select(LeaveRequestModel).where(LeaveRequestModel.request_id == request_id.upper()))
            return _row_to_record(row) if row else None

    def list_for_employee(self, employee_id: str) -> list[LeaveRecord]:
        with self.db.Session() as s:
            rows = s.scalars(select(LeaveRequestModel).where(LeaveRequestModel.employee_id == employee_id).order_by(LeaveRequestModel.id.desc())).all()
            return [_row_to_record(r) for r in rows]


class SessionStore:
    '''Durable session state, ordered transcript, stable thread mapping and rolling summaries.'''

    def __init__(self, db: Database) -> None:
        self.db = db

    def ensure_session(self, session_id: str) -> dict:
        with self.db.Session.begin() as s:
            row = s.get(ChatSessionModel, session_id)
            if row is None:
                row = ChatSessionModel(session_id=session_id, thread_id=str(uuid.uuid4()), state_json={})
                s.add(row)
                s.flush()
            return {'session_id': row.session_id, 'thread_id': row.thread_id}

    def thread_id(self, session_id: str) -> str | None:
        with self.db.Session() as s:
            row = s.get(ChatSessionModel, session_id)
            return row.thread_id if row else None

    def load_state(self, session_id: str) -> dict | None:
        with self.db.Session() as s:
            row = s.get(ChatSessionModel, session_id)
            return dict(row.state_json) if row and row.state_json is not None else None

    def save_state(self, session_id: str, state: dict) -> None:
        self.ensure_session(session_id)
        with self.db.Session.begin() as s:
            row = s.get(ChatSessionModel, session_id)
            row.state_json = state
            row.updated_at = datetime.now(timezone.utc)

    def append_message(self, session_id: str, role: str, content: str) -> int:
        self.ensure_session(session_id)
        with self.db.Session.begin() as s:
            s.execute(text('SELECT pg_advisory_xact_lock(hashtext(:key))'), {'key': f'chat:{session_id}'})
            seq = int(s.scalar(select(func.coalesce(func.max(ChatMessageModel.sequence_no), 0)).where(ChatMessageModel.session_id == session_id)) or 0) + 1
            s.add(ChatMessageModel(session_id=session_id, sequence_no=seq, role=role, content=content))
            row = s.get(ChatSessionModel, session_id)
            row.last_message_at = datetime.now(timezone.utc)
            row.updated_at = datetime.now(timezone.utc)
            row.status = 'ACTIVE'
            if role == 'user' and not row.title:
                row.title = content[:80]
            return seq

    def history(self, session_id: str, limit: int=50) -> list[dict]:
        with self.db.Session() as s:
            rows = s.scalars(select(ChatMessageModel).where(ChatMessageModel.session_id == session_id).order_by(ChatMessageModel.sequence_no.desc()).limit(limit)).all()
            return [{'role': r.role, 'content': r.content, 'created_at': r.created_at.isoformat(), 'sequence_no': r.sequence_no} for r in reversed(rows)]

    def all_history(self, session_id: str) -> list[dict]:
        with self.db.Session() as s:
            rows = s.scalars(select(ChatMessageModel).where(ChatMessageModel.session_id == session_id).order_by(ChatMessageModel.sequence_no.asc())).all()
            return [{'role': r.role, 'content': r.content, 'created_at': r.created_at.isoformat(), 'sequence_no': r.sequence_no} for r in rows]

    def sessions(self, limit: int=50) -> list[dict]:
        with self.db.Session() as s:
            rows = s.scalars(select(ChatSessionModel).order_by(ChatSessionModel.updated_at.desc()).limit(limit)).all()
            return [{'session_id': r.session_id, 'thread_id': r.thread_id, 'title': r.title, 'status': r.status, 'created_at': r.created_at.isoformat(), 'updated_at': r.updated_at.isoformat()} for r in rows]

    def get_summary(self, session_id: str) -> dict | None:
        with self.db.Session() as s:
            row = s.get(ChatSummaryModel, session_id)
            return {'summary': row.summary, 'covered_through_sequence': row.covered_through_sequence, 'version': row.version, 'updated_at': row.updated_at.isoformat()} if row else None

    def update_summary(self, session_id: str, summary: str, covered_through_sequence: int) -> None:
        with self.db.Session.begin() as s:
            row = s.get(ChatSummaryModel, session_id)
            if row is None:
                s.add(ChatSummaryModel(session_id=session_id, summary=summary, covered_through_sequence=covered_through_sequence, version=1))
            elif covered_through_sequence > row.covered_through_sequence:
                row.summary = summary
                row.covered_through_sequence = covered_through_sequence
                row.version += 1
                row.updated_at = datetime.now(timezone.utc)

    def mark_ended(self, session_id: str) -> None:
        with self.db.Session.begin() as s:
            row = s.get(ChatSessionModel, session_id)
            if row:
                row.status = 'ENDED'
                row.updated_at = datetime.now(timezone.utc)


