"""One chat turn, end to end.

    load session -> (fast path | LLM planner) -> run READ-ONLY intents now (policy, balance, status)
                 -> run the WRITE flow last (apply / modify / confirm / cancel) -> save -> reply

Why this order: read-only and policy intents never wait on a pending write, and the write flow's
follow-up question ("please confirm") naturally ends the message.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from datetime import date, datetime
from typing import Callable, Optional
from zoneinfo import ZoneInfo

from app import observability
from app.agent import formatter as fmt
from app.agent.leave_flow import LeaveFlow
from app.agent.models import Intent, Plan, SessionState, TurnResult
from app.agent.planner import Planner
from app.config import Settings
from app.domain.employees import EmployeeDirectory, normalize_employee_id
from app.domain.leave_service import LeaveService
from app.domain.models import LeaveRecord
from app.llm.client import LLMError
from app.rag.answerer import PolicyAnswer, PolicyAnswerer
from app.storage.session_repo import SessionRepository

log = logging.getLogger("agent.orchestrator")
observe = observability.observe

_EMP_RE = re.compile(r"\b[eE]\d{3,6}\b")
_REQ_RE = re.compile(r"\bLR-[0-9A-Fa-f]{8}\b", re.IGNORECASE)
# Deterministic fast path: bare confirmations work even when the LLM is down or misreads them.
_CONFIRM_WORDS = {"confirm", "confirmed", "yes", "y", "yes confirm", "yes, confirm", "ok confirm", "go ahead",
                  "yes go ahead", "yes please", "submit", "submit it", "please confirm", "confirm it"}
_CANCEL_WORDS = {"cancel", "cancel it", "no", "n", "never mind", "nevermind", "discard", "stop", "cancel request"}


def _norm(text: str) -> str:
    """Lower-case and keep only letters, commas and spaces (for the confirm/cancel fast path)."""
    return re.sub(r"[^a-z, ]", "", text.lower()).strip(" ,")


class Orchestrator:
    """Runs one chat turn: plan -> read-only tools -> write flow -> persist. Never raises to the caller."""

    def __init__(self, *, planner: Planner, answerer: PolicyAnswerer, leave_service: LeaveService,
                 flow: LeaveFlow, employees: EmployeeDirectory, sessions: SessionRepository,
                 settings: Settings, today_fn: Optional[Callable[[], date]] = None):
        """Wire the collaborators. `today_fn` overrides the clock (tests)."""
        self.planner, self.answerer, self.leave, self.flow = planner, answerer, leave_service, flow
        self.employees, self.sessions, self.settings = employees, sessions, settings
        tz = ZoneInfo(settings.timezone)
        self.today = today_fn or (lambda: datetime.now(tz).date())
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def _lock(self, session_id: str) -> threading.Lock:
        """Return the in-process lock that serialises turns of one session."""
        with self._guard:
            return self._locks.setdefault(session_id, threading.Lock())

    # ---------------------------------------------------------------------------------------
    @observe(name="chat_turn")
    def handle_turn(self, session_id: str, message: str) -> TurnResult:
        """Process one user message for one session and return the reply.

        Error boundaries, innermost first:
          1. per-intent (`_safe` and the write-flow boundary): one failing tool does not hide the others;
          2. turn-level catch-all: unexpected errors become a polite message, never a traceback;
          3. a persistence failure is logged and the reply is still returned.

        Args:
            session_id: Conversation key (isolation boundary).
            message: Raw user text (trimmed and capped at `max_message_chars`).

        Returns:
            TurnResult(session_id, reply, intents, draft_status, record).

        Side effects:
            Loads and saves session state and appends both messages to history. May create a leave
            record (only through a confirmed draft).
        """
        started = time.perf_counter()
        observability.update_trace(session_id=session_id, input=message)
        # PostgreSQL text/JSONB cannot store NUL characters, so strip them before anything is saved.
        message = (message or "").replace("\x00", "").strip()[: self.settings.max_message_chars]
        had_failure = False
        with self._lock(session_id):  # serialise turns of ONE session; other sessions run in parallel
            try:
                state = self.sessions.load(session_id) or SessionState(session_id)
            except Exception:  # do NOT continue with a blank state: saving it would wipe the real one
                log.exception("session=%s failed to load session state", session_id)
                observability.score_trace("turn_success", 0, data_type="BOOLEAN", comment="session load failed")
                return TurnResult(session_id, fmt.internal_error(), ["error"], None)
            try:
                result, had_failure = self._run(state, message)
            except Exception:  # never leak a traceback to the user
                log.exception("session=%s unhandled error", session_id)
                had_failure = True
                result = TurnResult(session_id, fmt.internal_error(), ["error"], state.draft_status)
            try:
                self.sessions.save(state)
                self.sessions.append_message(session_id, "user", message)
                self.sessions.append_message(session_id, "assistant", result.reply)
            except Exception:
                log.exception("session=%s failed to persist session", session_id)
                had_failure = True
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        observability.update_trace(output=result.reply, metadata={"intents": result.intents})
        observability.score_trace("turn_success", 0 if had_failure else 1, data_type="BOOLEAN")
        observability.score_trace("intent_count", len(result.intents), data_type="NUMERIC")
        observability.score_trace("leave_submitted", 1 if result.record is not None else 0, data_type="BOOLEAN")
        observability.score_trace("turn_latency_ms", latency_ms, data_type="NUMERIC")
        return result

    # ---------------------------------------------------------------------------------------
    def _run(self, state: SessionState, message: str) -> tuple[TurnResult, bool]:
        """Plan the message, run read-only intents, then the write flow, and build the reply."""
        sid, today = state.session_id, self.today()
        if not message:
            return TurnResult(sid, fmt.greeting(), ["greeting"], state.draft_status), False

        plan = self._fast_path(state, message)
        if plan is None:
            history = self.sessions.recent_messages(sid, self.settings.history_window)
            try:
                plan = self.planner.plan(message, state, history, today)
            except LLMError:
                log.warning("session=%s planner unavailable", sid)
                return TurnResult(sid, fmt.llm_down(), ["llm_unavailable"], state.draft_status), True

        parts: list[str] = []
        employee_changed = self._capture_employee(state, plan, message, parts)
        employee_asked = False
        had_failure = False

        # 1) read-only / policy intents: execute immediately, in the order the user asked.
        #    Each tool call is wrapped by _safe, so one failure never wipes out the other answers.
        for intent in plan.intents:
            if intent.type == "policy_question" and intent.question:
                text, failed = self._safe(sid, "answer your policy question", self._policy, intent.question)
                parts.append(text)
                if failed is None or failed:
                    had_failure = True
            elif intent.type == "check_balance":
                text, asked = self._safe(sid, "check your leave balance", self._balance, state)
                parts.append(text)
                if asked is None:
                    had_failure = True
                else:
                    employee_asked |= asked
            elif intent.type == "leave_status":
                text, asked = self._safe(sid, "look up your leave request", self._status, state, intent)
                parts.append(text)
                if asked is None:
                    had_failure = True
                else:
                    employee_asked |= asked
            elif intent.type == "unsupported":
                parts.append(fmt.unsupported(intent.text))
            elif intent.type == "greeting":
                if all(i.type == "greeting" for i in plan.intents) and not (employee_changed and state.draft):
                    parts.append(fmt.greeting())

        # 2) write flow (at most one outcome per turn)
        #    It has its own boundary, so a database error here keeps the read-only answers above.
        record = None
        try:
            record = self._write_flow(state, plan, today, employee_changed, employee_asked, parts)
        except Exception:
            log.exception("session=%s write flow failed", sid)
            had_failure = True
            if employee_changed and state.draft:
                state.draft.invalidate_confirmation()  # never keep a summary made for another employee
            parts.append(fmt.write_error())

        reply = "\n\n".join(p for p in parts if p) or fmt.greeting()
        log.info("session=%s intents=%s draft=%s record=%s", sid, [i.type for i in plan.intents],
                 state.draft_status, record.request_id if record else None)
        return TurnResult(sid, reply, [i.type for i in plan.intents], state.draft_status, record), had_failure

    # ---- helpers --------------------------------------------------------------------------
    @staticmethod
    def _safe(session_id: str, what: str, fn: Callable[..., tuple[str, bool]], *args) -> tuple[str, Optional[bool]]:
        """Per-intent error boundary around one read-only tool call.

        Fix for the Task 1 finding "only ToolInputError was caught". ANY exception from the tool
        is logged with its traceback and becomes a short message for that part of the reply only.

        Args:
            session_id: For log correlation.
            what: Human phrase for the failed action ("check your leave balance").
            fn: Helper returning (reply_text, employee_was_asked_or_failed).
            *args: Positional arguments for `fn`.

        Returns:
            `fn(*args)` on success, else (formatter.tool_error(what), None).
        """
        try:
            return fn(*args)
        except Exception:
            log.exception("session=%s tool failure while trying to %s", session_id, what)
            return fmt.tool_error(what), None

    def _fast_path(self, state: SessionState, message: str) -> Optional[Plan]:
        """Plan confirm/cancel in code (no LLM) when a draft exists and the message is a bare yes/no."""
        word = _norm(message)
        if state.draft is None:
            return Plan([Intent("confirm")]) if word in _CONFIRM_WORDS else None
        if word in _CANCEL_WORDS:
            return Plan([Intent("cancel_draft")])
        if word in _CONFIRM_WORDS and state.draft.awaiting_confirmation:
            return Plan([Intent("confirm")])
        return None

    def _capture_employee(self, state: SessionState, plan: Plan, message: str, parts: list[str]) -> bool:
        """Remember the employee id for the whole session. Resolves explicit IDs or known employee
        names deterministically and ignores hallucinated LLM IDs not present in `message`. Returns
        True if the id CHANGED while a draft existed (modification -> confirmation invalidated)."""
        id_match = _EMP_RE.search(message)
        emp_id = normalize_employee_id(id_match.group(0)) if id_match else None
        if not emp_id:
            named = self.employees.find_in_text(message) or self.employees.find_by_name(plan.employee_name)
            if named:
                emp_id = named.employee_id
            elif plan.employee_id and re.search(rf"\b{re.escape(plan.employee_id)}\b", message, re.IGNORECASE):
                emp_id = normalize_employee_id(plan.employee_id)
        if not emp_id:
            return False
        if self.employees.get(emp_id) is None:
            parts.append(fmt.unknown_employee(emp_id))
            return False
        changed = state.employee_id is not None and state.employee_id != emp_id and state.draft is not None
        state.employee_id = emp_id
        return changed

    def _policy(self, question: str) -> tuple[str, bool]:
        """Run tool `rag.answer` and format it. An LLM outage degrades only this question."""
        try:
            ans: PolicyAnswer = self.answerer.answer(question)
        except LLMError:
            return fmt.policy_llm_failure(question), True
        return fmt.policy_answer(ans), False

    def _balance(self, state: SessionState) -> tuple[str, bool]:
        """Run tool `get_balances`. Returns (text, asked_for_employee_id)."""
        if not state.employee_id:
            return fmt.need_employee("check your leave balance"), True
        emp = self.employees.get(state.employee_id)
        return fmt.balances(emp, self.leave.get_balances(emp.employee_id)), False

    def _status(self, state: SessionState, intent: Intent) -> tuple[str, bool]:
        """Run tool `get_request` / `list_requests`.

        Lookup order: explicit ID -> this session's last request -> the employee's recent requests.
        The session must know the employee ID, and another employee's request is never revealed.
        """
        if not state.employee_id:
            return fmt.need_employee("look up your leave request"), True
        rid = intent.request_id and (_REQ_RE.search(intent.request_id) or [None])[0]
        if rid:
            rec = self._own(state, self.leave.get_request(rid))
            return (fmt.status_one(rec) if rec else fmt.status_none()), False
        if state.last_request_id:
            rec = self._own(state, self.leave.get_request(state.last_request_id))
            if rec:  # skipped when the session has since switched to another employee
                return fmt.status_one(rec), False
        recs = self.leave.list_requests(state.employee_id)
        return (fmt.status_many(recs) if recs else fmt.status_none()), False

    @staticmethod
    def _own(state: SessionState, rec: Optional[LeaveRecord]) -> Optional[LeaveRecord]:
        """Return `rec` only if it belongs to the session's current employee, else None."""
        return rec if rec and rec.employee_id == state.employee_id else None

    def _write_flow(self, state, plan, today, employee_changed, employee_asked, parts):
        """Apply at most one write-side outcome (cancel / update draft / confirm). Returns a created record or None."""
        types = {i.type for i in plan.intents}
        applies = [i for i in plan.intents if i.type == "apply_leave"]

        if "cancel_draft" in types and not applies:
            parts.append(self.flow.cancel(state))
            return None

        if applies or (employee_changed and state.draft):
            merged = Intent("apply_leave")  # several apply intents in one message -> last non-null wins
            for i in applies:
                for f in ("leave_type", "start_date_text", "days"):
                    if getattr(i, f) is not None:
                        setattr(merged, f, getattr(i, f))
            upd = self.flow.update_draft(state, merged, today, force_changed=employee_changed,
                                         employee_already_asked=employee_asked)
            if "confirm" in types and not upd.changed and state.draft and state.draft.awaiting_confirmation:
                text, record = self.flow.confirm(state, today)  # "yes, confirm 2 days" with nothing new
                parts.append(text)
                return record
            parts.append(upd.message)
            if "confirm" in types and upd.changed and state.draft and state.draft.awaiting_confirmation:
                parts.append(fmt.reconfirm_after_change())
            return None

        if "confirm" in types:
            text, record = self.flow.confirm(state, today)
            parts.append(text)
            return record
        return None
