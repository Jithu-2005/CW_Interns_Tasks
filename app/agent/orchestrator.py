'''The conversational agent: routing -> deterministic tools -> confirmation state machine.

Safety design:
  * The LLM only classifies the message (router) and phrases grounded policy answers (QA).
  * Leave records are written ONLY by `_confirm`, which is triggered by a deterministic match of an
    explicit confirmation phrase - never by LLM output - and which re-validates everything first.
'''

from __future__ import annotations
import hashlib
import json
import logging
import re
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from app.agent.router import (EMPLOYEE_ID_RE, REQUEST_ID_RE, Intent, IntentRouter)
from app.agent.state import (AWAITING_CONFIRMATION, IDLE, SessionState)
from app.agent.tools import build_tools
from app.leave.repository import SessionStore
from app.observability import observe_chat_turn
from app.leave.service import (LEAVE_TYPES, STATUS_PENDING_MEDICAL, LeaveService, status_for)
from app.llm.base import LLMError
from app.rag.qa import PolicyQA
log = logging.getLogger(__name__)
MAX_POLICY_QUESTIONS_PER_MESSAGE = 5
CONFIRM_PHRASES = {'y', 'yes', 'submit', 'confirm', 'proceed', 'confirmed', 'go ahead', 'i confirm', 'submit it', 'confirm it', 'yes please', 'yes submit', 'yes confirm', 'yes go ahead', 'yes i confirm', 'please confirm', 'confirm request'}
CANCEL_PHRASES = {'n', 'no', 'nope', 'stop', 'abort', 'cancel', 'discard', 'nevermind', 'cancel it', 'forget it', 'no cancel', 'never mind', 'dont submit', 'cancel leave', 'do not submit', 'cancel request', 'cancel the request', 'cancel leave request'}
FIELD_LABELS = {'employee_id': 'your employee ID (for example E101)', 'leave_type': 'the leave type (annual, sick or casual)', 'start_date': "the start date (for example 2026-12-07 or 'next Monday')", 'days': 'the number of days (a whole number)'}
GENERIC_ERROR = 'Sorry, something went wrong on my side while handling that. Nothing was changed. Please try again.'
LLM_DOWN = "I'm having trouble reaching my language model right now, so I couldn't interpret that message. Nothing was changed. Please try again in a moment. (Replying 'confirm' or 'cancel' to a pending request still works.)"
HELP = 'I can help with: HR policy questions (leave, WFH, holidays, travel, benefits), checking your leave balances, applying for annual/sick/casual leave, and checking the status of a leave request. What would you like to do?'

@dataclass
class ChatResult:
    reply: 'str'
    intents: 'list[str]' = field(default_factory=list)
    stage: 'str' = IDLE
    employee_id: 'str | None' = None
    draft: 'dict' = field(default_factory=dict)
    request_id: 'str | None' = None

def _norm(message: str) -> str:
    return re.sub('\\s+', ' ', re.sub('[^a-z0-9 ]', ' ', message.lower().replace("'", ''))).strip()

def _plural(n: int) -> str:
    return f'{n} day' + ('' if n == 1 else 's')

def _fmt_date(iso: str) -> str:
    return f'{date.fromisoformat(iso):%A, %d %b %Y}'

class Assistant:
    def __init__(self, router: IntentRouter, qa: PolicyQA, leave: LeaveService, store: SessionStore, summary_every_messages: int=10) -> None:
        self.router, self.qa, self.leave, self.store = router, qa, leave, store
        self.summary_every_messages = max(2, summary_every_messages)
        self.tools = build_tools(leave, qa)
        self._locks = defaultdict(threading.Lock)
        self._locks_guard = threading.Lock()

    
    def handle_message(self, session_id: str, message: str) -> ChatResult:
        identity = self.store.ensure_session(session_id)

        with observe_chat_turn(
            session_id, identity.get("thread_id")
        ) as observation:

            with self._locks_guard:
                lock = self._locks[session_id]

            with lock:
                try:
                    result = self._handle(session_id, message)

                except Exception:
                    log.exception(
                        "unhandled error session=%s",
                        session_id,
                    )

                    state = self._load(session_id)

                    result = ChatResult(
                        GENERIC_ERROR,
                        [],
                        state.stage,
                        state.employee_id,
                        dict(state.draft),
                    )

            if observation is not None:
                try:
                    observation.update(
                        output={
                            "status": "completed",
                            "reply_length": len(result.reply),
                            "intent_count": len(result.intents),
                        }
                    )
                except Exception:
                    log.debug(
                        "Could not update chat observation",
                        exc_info=True,
                    )

            return result


    def get_state(self, session_id: str) -> SessionState:
        return self._load(session_id)

    def _load(self, session_id: str) -> SessionState:
        data = self.store.load_state(session_id)
        if data:
            return SessionState.from_dict(data)
        return SessionState(session_id=session_id)

    def _handle(self, session_id: str, message: str) -> ChatResult:
        state = self._load(session_id)
        recent = self.store.history(session_id, limit=6)
        msg = message.strip()
        self.store.append_message(session_id, 'user', msg)
        log.info('turn session=%s stage=%s msg=%r', session_id, state.stage, msg[:200])
        created = []
        names = []
        reply = self._process(state, msg, recent, created, names)
        self.store.save_state(session_id, state.to_dict())
        last_sequence = self.store.append_message(session_id, 'assistant', reply)
        self._refresh_summary(session_id, last_sequence)
        return ChatResult(reply, names, state.stage, state.employee_id, dict(state.draft), created[0] if created else None)

    def _refresh_summary(self, session_id: str, latest_sequence: int, force: bool=False) -> None:
        '''Maintain a rolling summary without deleting or replacing transcript rows.'''

        try:
            existing = self.store.get_summary(session_id)
            covered = int(existing['covered_through_sequence']) if existing else 0
        except Exception as exc:
            log.warning('summary update skipped session=%s error=%s', session_id, type(exc).__name__)
        try:
            new_messages = [m for m in self.store.all_history(session_id) if m['sequence_no'] > covered]
            if not force:
                if len(new_messages) < self.summary_every_messages:
                    return
            if not new_messages:
                return
            previous = existing['summary'] if existing else ''
            transcript = '\\n'.join((f'{m['role']}: {m['content']}' for m in new_messages))
            result = self.router.llm.complete_json('You summarize HR assistant conversations. Return JSON only: {\\"summary\\": \\"...\\"}. Preserve employee-stated facts, unresolved questions, leave-request details and confirmation status. Do not invent facts. Exclude secrets and unnecessary personal data.', f'Previous summary:\\n{previous or '(none)'}\\n\\nNew messages to incorporate:\\n{transcript}')
            summary = str(result.get('summary', '')).strip()
            if summary:
                self.store.update_summary(session_id, summary, max((m['sequence_no'] for m in new_messages)))
                return
            return
        except Exception as exc:
            log.warning('summary update skipped session=%s error=%s', session_id, type(exc).__name__)

    def _process(self, state: SessionState, msg: str, recent: list[dict], created: list[str], names: list[str]) -> str:
        norm = _norm(msg)
        if norm in CONFIRM_PHRASES:
            names.append('confirm')
            if state.stage == AWAITING_CONFIRMATION:
                return self._confirm(state, created)
            return "There's no leave request waiting for confirmation right now. Tell me what leave you'd like to apply for and I'll set it up."
        if norm in CANCEL_PHRASES:
            names.append('cancel_draft')
            if state.stage == AWAITING_CONFIRMATION or state.has_draft():
                state.clear_draft()
                log.info('draft cancelled session=%s', state.session_id)
                return "Okay, I've cancelled that leave request. No record was created."
            return "There's no leave request in progress to cancel. (I can't cancel leave that was already submitted - please use the HR portal for that.)"
        try:
            intents = self.router.route(msg, self._context(state, recent))
        except LLMError as exc:
            log.warning('router failed session=%s: %s', state.session_id, exc)
            return LLM_DOWN
        provided_ids = EMPLOYEE_ID_RE.findall(msg)
        if provided_ids:
            eid = provided_ids[-1].upper()
            if self.leave.directory.get(eid):
                intents = [intent for intent in intents if intent.type != 'unsupported' if not any((word in (intent.text or '').lower() for word in ('employee', 'employee id', 'providing employee')))]
        names.extend((i.type for i in intents))
        parts = []
        id_set_now = False
        if (m := EMPLOYEE_ID_RE.findall(msg)):
            eid = m[-1].upper()
            if self.leave.directory.get(eid):
                if state.employee_id != eid:
                    if state.stage == AWAITING_CONFIRMATION:
                        parts.append('You changed the employee ID, so my previous confirmation prompt is no longer valid.')
                        state.stage, state.fingerprint = IDLE, None
                    state.employee_id = eid
                id_set_now = True
            else:
                parts.append(f"I couldn't find an employee with ID {eid}. Please double-check it.")
                if state.employee_id:
                    log.info('unknown employee id %s - clearing stale employee context session=%s', eid, state.session_id)
                    state.employee_id = None
                    state.stage, state.fingerprint = IDLE, None
                state.awaiting_field = 'employee_id'
        done = set()
        if state.employee_id and state.deferred:
            for kind in state.deferred:
                done.add(kind)
                parts.append(self._run_read(state, kind, None, msg) or '')
            state.deferred = []
        policy_count, unsupported, apply_intents, cancel_flag = 0, [], [], False
        for it in intents:
            if it.type == 'policy_question':
                policy_count += 1
                if policy_count <= MAX_POLICY_QUESTIONS_PER_MESSAGE:
                    parts.append(self._policy_block(it.question or ''))
                    continue
                continue
            if it.type in ('check_balance', 'leave_status'):
                if it.type in done and it.type == 'check_balance':
                    continue
                block = self._run_read(state, it.type, it.request_id, msg)
                if block:
                    parts.append(block)
                    continue
                continue
            if it.type == 'unsupported':
                unsupported.append(it.text or 'that request')
                continue
            if it.type == 'apply_leave':
                apply_intents.append(it)
                continue
            if it.type != 'cancel_draft':
                continue
            cancel_flag = True
            continue
        if policy_count > MAX_POLICY_QUESTIONS_PER_MESSAGE:
            parts.append(f'I answered the first {MAX_POLICY_QUESTIONS_PER_MESSAGE} policy questions; please ask the rest in a new message.')
        for text in unsupported:
            parts.append(f'I can\'t help with "{text}" - it\'s outside what I can do here (HR policy questions, leave balances, applying for leave and checking request status).')
        if cancel_flag and not apply_intents:
            if state.has_draft() or state.stage != IDLE:
                state.clear_draft()
                parts.append("Okay, I've discarded the leave request in progress. No record was created.")
            else:
                parts.append("There's no leave request in progress to discard.")
        elif apply_intents:
            was_awaiting = state.stage == AWAITING_CONFIRMATION
            changed = self._merge(state, apply_intents, parts)
            if was_awaiting and changed:
                parts.append("Since you changed the request, my earlier confirmation prompt is no longer valid - I've re-checked all the rules:")
            self._progress(state, parts)
        elif state.has_draft():
            if id_set_now:
                self._progress(state, parts)
            elif state.stage == AWAITING_CONFIRMATION:
                parts.append("Reminder: your leave request is still waiting for confirmation. Reply 'confirm' to submit it, 'cancel' to discard it, or tell me what to change.")
            else:
                missing = state.missing()
                if missing:
                    parts.append(self._ask_for(state, missing))
        parts = [p for p in parts if p]
        if parts:
            return '\n\n'.join(parts)
        if id_set_now:
            emp = self.leave.directory.get(state.employee_id) or {}
            return f'Hello {emp.get('name', '')}! Your employee ID {state.employee_id} has been identified. I can help you with HR policies, leave balances, leave applications and request status. What would you like to do?'
        return HELP

    def _context(self, state: SessionState, recent: list[dict]) -> str:
        today = self.leave.today()
        stage = {AWAITING_CONFIRMATION: "awaiting the user's confirmation of a summary"}.get(state.stage, 'collecting details' if state.has_draft() else 'no leave request in progress')
        draft = ', '.join((f'{k}={v}' for k, v in state.draft.items() if v is not None)) or 'empty'
        convo = '\n'.join((f'{m['role']}: {m['content'][:400]}' for m in recent[-6:])) or '(none)'
        return f'Today: {today:%A}, {today.isoformat()}\nEmployee ID known: {state.employee_id or 'no'}\nLeave request draft: {draft}\nDraft stage: {stage}\nThe assistant is currently waiting for: {state.awaiting_field or 'nothing'}\nRecent conversation:\n{convo}'

    def _policy_block(self, question: str) -> str:
        ans = self.tools.search_policy(question=question)
        return f'Policy question: {question}\n{ans.text}'

    def _run_read(self, state: SessionState, kind: str, request_id: str | None, msg: str) -> str | None:
        if kind == 'check_balance':
            if not state.employee_id:
                if kind not in state.deferred:
                    state.deferred.append(kind)
                state.awaiting_field = state.awaiting_field or 'employee_id'
                return 'To check your leave balance I need your employee ID (for example E101).'
            log.info('tool get_balances emp=%s', state.employee_id)
            bal = self.tools.get_leave_balance(employee_id=state.employee_id)
            emp = self.leave.directory.get(state.employee_id) or {}
            lines = [f'Leave balances for {state.employee_id} ({emp.get('name', '')}):']
            for t in LEAVE_TYPES:
                b = bal[t]
                extra = f' ({b.base} granted, {b.booked} already requested)' if b.booked else ''
                lines.append(f'  - {t.capitalize()}: {_plural(b.available)} available{extra}')
            return '\n'.join(lines)
        rid = None
        for candidate in msg, request_id or '':
            if not (mm := REQUEST_ID_RE.search(candidate)):
                continue
            rid = mm.group(0).upper()
            break
        if rid:
            log.info('tool get_request id=%s', rid)
            rec = self.tools.get_leave_status(request_id=rid)
            if not rec:
                return f"I couldn't find a leave request with ID {rid}."
            if state.employee_id and rec.employee_id != state.employee_id:
                return f"Request {rid} belongs to a different employee, so I can't show it in this session."
            return self._describe_record(rec)
        if not state.employee_id:
            if kind not in state.deferred:
                state.deferred.append(kind)
            state.awaiting_field = state.awaiting_field or 'employee_id'
            return 'To check a leave request I need either the request ID (like LR-1001) or your employee ID.'
        recs = self.tools.list_leave_requests(employee_id=state.employee_id)
        if not recs:
            return f'{state.employee_id} has no leave requests on file.'
        return 'Your leave requests (most recent first):\n' + '\n'.join((self._describe_record(r) for r in recs[:5]))

    @staticmethod
    def _describe_record(rec) -> str:
        return f'  - {rec.request_id}: {rec.leave_type} leave, {_plural(rec.days)} from {rec.start_date} - status {rec.status} (employee {rec.employee_id})'

    def _merge(self, state: SessionState, intents: list[Intent], parts: list[str]) -> bool:
        changed = False
        for it in intents:
            if it.leave_type == 'other':
                parts.append('I can only submit annual, sick or casual leave through chat. For other leave types (parental, bereavement, marriage, comp-off ...) please use the HR portal - I can still answer policy questions about them.')
            elif it.leave_type and state.draft['leave_type'] != it.leave_type:
                state.draft['leave_type'], changed = it.leave_type, True
            if it.start_date_text:
                d = self.tools.resolve_date(text=it.start_date_text)
                if d is None:
                    parts.append(f'I couldn\'t understand the date "{it.start_date_text}". Please give it like 2026-12-07 or \'next Monday\'.')
                elif state.draft['start_date'] != d.isoformat():
                    state.draft['start_date'], changed = d.isoformat(), True
            if it.days is None:
                continue
            if state.draft['days'] == it.days:
                continue
            state.draft['days'], changed = it.days, True
            continue
        return changed

    def _progress(self, state: SessionState, parts: list[str]) -> None:
        '''Validate the draft, drop offending fields, ask for what is missing, or request confirmation.'''

        if not state.has_draft():
            missing = state.missing()
            if missing:
                parts.append(self._ask_for(state, missing))
            return
        d = state.draft
        violations = self.tools.validate_leave_request(employee_id=state.employee_id, leave_type=d['leave_type'], start_date=d['start_date'], days=d['days'])
        for v in violations:
            log.info('validation rejected session=%s code=%s', state.session_id, v.code)
            parts.append(f"I can't proceed with that: {v.message}")
            if v.field in d:
                d[v.field] = None
        if violations:
            state.stage, state.fingerprint = IDLE, None
        missing = state.missing()
        if missing:
            state.stage, state.fingerprint = IDLE, None
            parts.append(self._ask_for(state, missing))
            return
        status = status_for(d['leave_type'], d['days'])
        state.fingerprint = self._fingerprint(state.employee_id, d, status)
        state.stage, state.awaiting_field = AWAITING_CONFIRMATION, None
        parts.append(self._summary(state, status))

    def _ask_for(self, state: SessionState, missing: list[str]) -> str:
        state.awaiting_field = missing[0]
        d = state.draft
        have = []
        if state.employee_id:
            have.append(f'employee {state.employee_id}')
        if d['leave_type']:
            have.append(f'{d['leave_type']} leave')
        if d['start_date']:
            have.append(f'starting {d['start_date']}')
        if d['days'] is not None:
            have.append(_plural(d['days']) if isinstance(d['days'], int) else str(d['days']))
        so_far = f'So far I have: {', '.join(have)}. ' if have else ''
        return f'{so_far}To continue with your leave request I still need: ' + '; '.join((FIELD_LABELS[f] for f in missing)) + '.'

    def _summary(self, state: SessionState, status: str) -> str:
        d, emp = state.draft, self.leave.directory.get(state.employee_id) or {}
        remaining = self.tools.get_leave_balance(employee_id=state.employee_id)[d['leave_type']].available - d['days']
        lines = ['Please review your leave request:', f'  - Employee ID: {state.employee_id} ({emp.get('name', '')})', f'  - Leave type: {d['leave_type'].capitalize()}', f'  - Start date: {_fmt_date(d['start_date'])}', f'  - Days: {d['days']}', f'  - Resulting status: {status}', f'  - Balance after submission: {_plural(remaining)} of {d['leave_type']} leave']
        if status == STATUS_PENDING_MEDICAL:
            lines.append('Note: sick leave of more than 2 consecutive days needs a medical certificate from a registered medical practitioner, so it goes to medical document review.')
        lines.append("Reply 'confirm' to submit, 'cancel' to discard, or tell me what to change. Nothing is saved until you confirm.")
        return '\n'.join(lines)

    @staticmethod
    def _fingerprint(employee_id, draft: dict, status: str) -> str:
        payload = json.dumps([employee_id, draft['leave_type'], draft['start_date'], draft['days'], status])
        return hashlib.sha256(payload.encode()).hexdigest()

    def _confirm(self, state: SessionState, created: list[str]) -> str:
        d, parts = state.draft, []
        violations = self.tools.validate_leave_request(employee_id=state.employee_id, leave_type=d['leave_type'], start_date=d['start_date'], days=d['days'])
        fresh = None
        if not violations and not state.missing():
            fresh = self._fingerprint(state.employee_id, d, status_for(d['leave_type'], d['days']))
        if violations or fresh is None or fresh != state.fingerprint:
            log.warning('confirmation rejected (stale/invalid) session=%s', state.session_id)
            parts.append('That confirmation is no longer valid because the request changed or failed re-validation. Nothing was saved.')
            self._progress(state, parts)
            return '\n\n'.join(parts)
        try:
            rec = self.tools.submit_leave_request(employee_id=state.employee_id, leave_type=d['leave_type'], start_date=d['start_date'], days=d['days'])
        except ValueError as exc:
            log.warning('submit rejected session=%s: %s', state.session_id, exc)
            state.stage, state.fingerprint = IDLE, None
            parts.append(f"I couldn't create the request: {exc} Nothing was saved.")
            self._progress(state, parts)
            return '\n\n'.join(parts)
        created.append(rec.request_id)
        remaining = self.tools.get_leave_balance(employee_id=rec.employee_id)[rec.leave_type].available
        lines = ['Your leave request has been submitted.', f'  - Request ID: {rec.request_id}', f'  - Employee ID: {rec.employee_id}', f'  - Leave type: {rec.leave_type.capitalize()}', f'  - Start date: {_fmt_date(rec.start_date)}', f'  - Days: {rec.days}', f'  - Status: {rec.status}', f'  - Remaining {rec.leave_type} balance: {_plural(remaining)}']
        if rec.status == STATUS_PENDING_MEDICAL:
            lines.append('Please submit your medical certificate to HR Operations after you return to work.')
        lines.append('You can ask me for its status any time using the request ID.')
        state.clear_draft()
        return '\n'.join(lines)


# WARNING: Decompyle incomplete
