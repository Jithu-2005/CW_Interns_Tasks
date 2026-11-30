"""All user-facing text for deterministic paths. Keeping wording here (not in the LLM) makes
confirmation/rejection messages exact and testable."""
from __future__ import annotations

from typing import Optional

from app.domain.employees import Employee
from app.domain.models import STATUS_PENDING_MEDICAL, BalanceInfo, LeaveInput, LeaveRecord
from app.domain.rules import Violation
from app.rag.answerer import PolicyAnswer

_FIELD_PROMPTS = {
    "employee_id": "your employee ID (e.g. E101)",
    "leave_type": "the leave type (annual, sick or casual)",
    "start_date": "the start date (e.g. 2026-12-07 or 'next Monday')",
    "days": "the number of days",
}
CAPABILITIES = (
    "I can answer questions about HR policies (leave, WFH, holidays, travel, benefits), check your leave "
    "balances, submit leave requests and look up the status of a request."
)


def greeting() -> str:
    """Welcome text listing what the assistant can do."""
    return "Hi! " + CAPABILITIES


def unsupported(text: Optional[str]) -> str:
    """Reply for a request outside the assistant's scope."""
    what = f"“{text}”" if text else "that request"
    return (f"I can't help with {what} - it's outside what I can do. {CAPABILITIES} "
            "For anything else, please use the HR portal or contact People Operations.")


def policy_answer(ans: PolicyAnswer) -> str:
    """A cited policy answer, or the 'not in the knowledge base' refusal."""
    if not ans.answerable:
        return (f"**{ans.question}**\nThis information isn't available in the HR knowledge base, "
                "so I can't answer it.")
    sources = "; ".join(ans.citations)
    return f"**{ans.question}**\n{ans.text}\n_Source: {sources}_"


def policy_llm_failure(question: str) -> str:
    """Reply when the LLM fails while answering one policy question."""
    return (f"**{question}**\nI couldn't reach the language model to answer this right now. "
            "Please try again in a moment.")


def balances(emp: Employee, bal: dict[str, BalanceInfo]) -> str:
    """List an employee's available days per leave type."""
    lines = [f"**Leave balances for {emp.name} ({emp.employee_id})**"]
    for lt, b in bal.items():
        extra = f" ({b.in_requests} day(s) already in submitted requests)" if b.in_requests else ""
        lines.append(f"- {lt.title()}: {b.available} day(s) available{extra}")
    return "\n".join(lines)


def need_employee(for_what: str) -> str:
    """Ask for the employee ID."""
    return f"Please tell me your employee ID (e.g. E101) so I can {for_what}."


def unknown_employee(emp_id: str) -> str:
    """Report an employee ID that does not exist."""
    return f"I couldn't find an employee with ID '{emp_id}'. Please check it and try again."


def ask_missing(missing: list[str], *, employee_already_asked: bool = False) -> str:
    """Ask only for the leave details that are still missing."""
    wanted = [m for m in missing if not (employee_already_asked and m == "employee_id")]
    if not wanted:
        return "Once I have your employee ID, I'll validate your leave request."
    items = [_FIELD_PROMPTS[m] for m in wanted]
    joined = items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]
    return f"To continue with your leave request I still need {joined}."


def rejection(violations: tuple[Violation, ...]) -> str:
    """Explain which rules a request broke."""
    bullets = "\n".join(f"- {v.message}" for v in violations)
    return f"I can't submit this leave request:\n{bullets}\nNothing has been submitted."


def confirmation_summary(emp: Employee, req: LeaveInput, status: str) -> str:
    """The exact summary the user must confirm before anything is written."""
    note = ""
    if status == STATUS_PENDING_MEDICAL:
        note = " - a medical certificate is required for sick leave longer than 2 consecutive days"
    return (
        "Please review your leave request:\n"
        f"- Employee: {emp.employee_id} ({emp.name})\n"
        f"- Leave type: {req.leave_type.title()}\n"
        f"- Start date: {req.start_date.strftime('%A, %d %b %Y')}\n"
        f"- Days: {int(req.days)}\n"
        f"- Resulting status: {status}{note}\n"
        'Reply **"confirm"** to submit, **"cancel"** to discard, or tell me what to change.'
    )


def submitted(rec: LeaveRecord) -> str:
    """Reply after a leave record has been created."""
    extra = (" Please upload a medical certificate when you return to work."
             if rec.status == STATUS_PENDING_MEDICAL else "")
    return (f"Your leave request has been recorded. Request ID: **{rec.request_id}** "
            f"({rec.leave_type} leave, {rec.days} day(s) from {rec.start_date.isoformat()}), "
            f"status **{rec.status}**.{extra}")


def status_line(rec: LeaveRecord) -> str:
    """One request as a bullet line."""
    return (f"- **{rec.request_id}**: {rec.leave_type} leave, {rec.days} day(s) from "
            f"{rec.start_date.isoformat()} - status **{rec.status}**")


def status_one(rec: LeaveRecord) -> str:
    """Status of a single request."""
    return "Leave request status:\n" + status_line(rec)


def status_many(recs: list[LeaveRecord]) -> str:
    """Status of several recent requests."""
    return "Your most recent leave requests:\n" + "\n".join(status_line(r) for r in recs)


def status_none() -> str:
    """No matching request."""
    return "I couldn't find any leave requests matching that."


def nothing_to_confirm() -> str:
    """Confirm was sent with no pending request."""
    return "There's no pending leave request waiting for confirmation."


def cancelled() -> str:
    """A pending draft was discarded."""
    return "Okay, I've discarded the pending leave request. No leave record was created."


def nothing_to_cancel() -> str:
    """Cancel was sent with no pending draft."""
    return ("There's no pending leave request to cancel. (Already-submitted requests can't be cancelled "
            "through this assistant - please use the HR portal.)")


def reconfirm_after_change() -> str:
    """Remind the user that a change voids the earlier confirmation."""
    return "Since the details changed, your earlier confirmation no longer applies - please confirm again."


def llm_down() -> str:
    """Reply when the planner cannot reach the LLM."""
    return ("I'm having trouble reaching my language model right now, so I couldn't interpret that. "
            "Please try again shortly. (If a request is waiting for confirmation, you can still reply "
            '"confirm" or "cancel".)')


def internal_error() -> str:
    """Generic reply for an unexpected failure."""
    return "Sorry, something went wrong on my side. Nothing was submitted. Please try again."


def write_error() -> str:
    """Failure in the apply / confirm / cancel step; read-only answers in the same reply still stand."""
    return ("Sorry, something went wrong while processing your leave request. Please ask for the status "
            "of your requests before trying again, so you don't submit it twice.")


def tool_error(what: str) -> str:
    """Per-intent failure message: only THIS part of the reply failed, other intents still answered."""
    return f"Sorry, something went wrong while trying to {what}. Please try that part again in a moment."
