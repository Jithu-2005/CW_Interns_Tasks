"""Test utilities: a scripted LLM (no network) and an app factory pinned to a fixed 'today'."""
from __future__ import annotations

import dataclasses
import os
import unittest
import uuid
from datetime import date

import psycopg
from psycopg import sql

from app.config import Settings
from app.container import build_container

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL") or Settings.from_env().database_url
TODAY = date(2026, 11, 30)  # a Monday -> "next Monday" == 2026-12-07


class UnexpectedLLMCall(BaseException):
    """BaseException on purpose: the orchestrator's catch-all (Exception) must NOT hide a test bug."""


class ScriptedLLM:
    """Returns queued JSON dicts per call name. An Exception in the queue is raised (outage simulation)."""

    configured = True

    def __init__(self, planner=None, answers=None):
        self.queues = {"planner-llm": list(planner or []), "policy-answer-llm": list(answers or [])}
        self.calls: list[str] = []

    def complete_json(self, *, name, system, user, model):
        self.calls.append(name)
        queue = self.queues[name]
        if not queue:
            raise UnexpectedLLMCall(f"unexpected LLM call: {name}")
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def n(self, name: str) -> int:
        return self.calls.count(name)


def plan(*intents, employee_id=None) -> dict:
    return {"employee_id": employee_id, "intents": list(intents)}


def policy(q): return {"type": "policy_question", "question": q}
def balance(): return {"type": "check_balance"}
def apply(leave_type=None, date=None, days=None):
    return {"type": "apply_leave", "leave_type": leave_type, "start_date_text": date, "days": days}
def status(request_id=None): return {"type": "leave_status", "request_id": request_id}
CONFIRM = {"type": "confirm"}
CANCEL = {"type": "cancel_draft"}
def unsupported(t): return {"type": "unsupported", "text": t}
def answer(text, ids=("c1",)): return {"answerable": True, "answer": text, "source_ids": list(ids)}
NOT_FOUND = {"answerable": False, "answer": "", "source_ids": []}


def drop_schema(schema: str) -> None:
    """Remove a throw-away test schema and everything in it."""
    with psycopg.connect(TEST_DATABASE_URL, autocommit=True, connect_timeout=5) as conn:
        conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))


def isolated_settings(case: unittest.TestCase) -> Settings:
    """Settings pointing at a unique PostgreSQL schema that is dropped when the test ends."""
    schema = f"test_{uuid.uuid4().hex}"
    case.addCleanup(drop_schema, schema)  # registered first, so it runs after the pools are closed
    return dataclasses.replace(Settings(), database_url=TEST_DATABASE_URL, db_schema=schema,
                               db_connect_timeout_s=5.0, retriever_backend="bm25")


class AppTestCase(unittest.TestCase):
    def setUp(self):
        self.settings = isolated_settings(self)

    def make(self, llm=None):
        """Build a fresh app (simulates a process restart) on the SAME database schema."""
        old = getattr(self, "container", None)
        if old:
            old.close()
        self.llm = llm or ScriptedLLM()
        self.container = build_container(self.settings, self.llm, today_fn=lambda: TODAY)
        self.addCleanup(self.container.close)
        self.orch = self.container.orchestrator
        return self.orch

    def chat(self, session, message):
        return self.orch.handle_turn(session, message)
