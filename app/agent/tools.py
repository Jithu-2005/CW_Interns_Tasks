"""Tool layer: every capability the agent can use is a documented, logged `@tool`.

The LLM never calls these directly. The orchestrator invokes them after the router has classified the
message, and the one write tool (`submit_leave_request`) is only reachable from the confirmation path.

`@tool` turns a plain function into a `Tool` object that carries:
  * `name`        - the function name (or an explicit override)
  * `description` - the function's docstring (so docs, logs and any future LLM tool-calling share one source)
  * `parameters`  - extracted from the signature (name, type, required)
  * `read_only`   - False marks tools that change data
and wraps the call with operational logging and error logging.
"""

from __future__ import annotations
import inspect
import logging
from dataclasses import dataclass
from datetime import date
from typing import Any, Callable
from app.leave.dates import resolve_date as _resolve_date
from app.leave.repository import LeaveRecord
from app.leave.service import (Balance, LeaveService, Violation)
from app.rag.qa import PolicyAnswer, PolicyQA
log = logging.getLogger('app.tools')

@dataclass
class Tool:
    name: 'str'
    description: 'str'
    parameters: 'dict[str, dict[str, Any]]'
    read_only: 'bool'
    fn: 'Callable[..., Any]'
    def __call__(self, **kwargs: Any) -> Any:
        log.info('tool call name=%s read_only=%s args=%s', self.name, self.read_only, _short(kwargs))
        try:
            result = self.fn(**kwargs)
        except Exception as exc:
            log.warning('tool error name=%s %s: %s', self.name, type(exc).__name__, exc)
            raise
        log.info('tool done name=%s result=%s', self.name, _short(result))
        return result

    def spec(self) -> dict[str, Any]:
        '''JSON-serialisable description of the tool (name, docstring, parameters).'''

        return {'name': self.name, 'description': self.description, 'parameters': self.parameters, 'read_only': self.read_only}


def _short(value: Any, limit: int=200) -> str:
    text = repr(value)
    if len(text) <= limit:
        return text
    return text[:limit - 3] + '...'

def tool(_fn: Callable[..., Any] | None=None, *, name: str | None=None, read_only: bool=True):
    '''Decorator that registers a function as an agent tool.

Usage:
    @tool
    def get_leave_balance(employee_id: str) -> dict: ...

    @tool(read_only=False)
    def submit_leave_request(...): ...

Args:
    name: Optional tool name; defaults to the function name.
    read_only: Set False for tools that write data.
'''

    def wrap(fn: Callable[..., Any]) -> Tool:
        doc = inspect.getdoc(fn)
        if not doc:
            raise ValueError(f"@tool function '{fn.__name__}' must have a docstring")
        params = {p.name: {'type': p.annotation if isinstance(p.annotation, str) else getattr(p.annotation, '__name__', str(p.annotation)), 'required': p.default is inspect.Parameter.empty} for p in inspect.signature(fn).parameters.values()}
        return Tool(name or fn.__name__, doc, params, read_only, fn)

    if _fn is not None:
        return wrap(_fn)
    return wrap

class ToolRegistry:
    '''Holds the tools; supports `registry.get_leave_balance(...)` and `registry["get_leave_balance"]`.'''

    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {t.name: t for t in tools}

    def __getitem__(self, name: str) -> Tool:
        return self._tools[name]

    def __getattr__(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            raise AttributeError(name) from None

    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self) -> list[dict[str, Any]]:
        return [t.spec() for t in self._tools.values()]


def build_tools(leave: LeaveService, qa: PolicyQA) -> ToolRegistry:
    '''Create the tool set bound to the given leave service and policy QA engine.'''

    @tool
    def search_policy(question: str) -> PolicyAnswer:
        '''Answer an HR policy question strictly from the policy knowledge base.

Retrieves the most relevant policy passages (BM25) and asks the LLM to answer using only those
passages. If nothing relevant exists, or the passages do not contain the answer, the result is
marked `answerable=False` and no fact is invented. Every answerable result carries the source
chunks (file, document ID, section) used for citation.

Args:
    question: A self-contained policy question, e.g. "Can I work from abroad?".

Returns:
    PolicyAnswer with `answerable`, `text` and `sources`.
'''

        return qa.answer(question)

    @tool
    def get_leave_balance(employee_id: str) -> dict[str, Balance]:
        '''Return the employee's current leave balances for annual, sick and casual leave.

Available days = granted balance (employees.json) minus days already requested and saved.

Args:
    employee_id: Employee ID such as "E101". Must exist in the employee directory.

Returns:
    Mapping of leave type to Balance(base, booked) with an `available` property.

Raises:
    KeyError: If the employee ID is unknown.
'''

        return leave.get_balances(employee_id)

    @tool
    def get_leave_status(request_id: str) -> LeaveRecord | None:
        '''Look up one saved leave request by its request ID.

Args:
    request_id: Request ID such as "LR-1001" (case-insensitive).

Returns:
    The LeaveRecord (employee, type, start date, days, status) or None if it does not exist.
'''

        return leave.get_request(request_id)

    @tool
    def list_leave_requests(employee_id: str) -> list[LeaveRecord]:
        '''List all saved leave requests of an employee, most recent first.

Args:
    employee_id: Employee ID such as "E101".

Returns:
    A possibly empty list of LeaveRecord objects.
'''

        return leave.list_requests(employee_id)

    @tool
    def resolve_date(text: str) -> date | None:
        '''Convert a natural-language date phrase into a concrete date using the server clock.

Understands ISO dates, "today", "tomorrow", "in N days", weekday names ("next Monday") and common
written formats ("15 Dec 2026"). Dates are resolved in code because LLMs make calendar mistakes.

Args:
    text: The user's own words for the date.

Returns:
    A date, or None if the phrase cannot be understood.
'''

        return _resolve_date(text, leave.today())

    @tool
    def validate_leave_request(employee_id: str | None, leave_type: str | None, start_date: str | None, days: Any) -> list[Violation]:
        '''Validate a (possibly partial) leave request against the deterministic business rules.

Only fields that are provided are checked. Rules: days must be a positive whole number and not
exceed the available balance; start_date must be valid and not in the past; casual leave is capped
at 3 consecutive days (leave_policy.md 4.3); a duplicate (employee, leave type, start date) is rejected.

Args:
    employee_id: Employee ID or None if not yet known.
    leave_type: "annual", "sick" or "casual", or None.
    start_date: ISO date string (YYYY-MM-DD) or None.
    days: Requested number of days, or None.

Returns:
    A list of Violation(field, code, message); empty means no rule is violated so far.
'''

        return leave.validate(employee_id, leave_type, start_date, days)

    @tool(read_only=False)
    def submit_leave_request(employee_id: str, leave_type: str, start_date: str, days: int) -> LeaveRecord:
        '''Create and persist a leave request. WRITE OPERATION.

Must only be called after the user explicitly confirmed an exact summary. Re-validates every rule,
then atomically re-checks balance and duplicates and inserts the record in PostgreSQL. The status is
PENDING_MEDICAL_DOC_REVIEW for sick leave longer than 2 days, otherwise SUBMITTED.

Args:
    employee_id: Employee ID such as "E101".
    leave_type: "annual", "sick" or "casual".
    start_date: ISO date string (YYYY-MM-DD), today or later.
    days: Positive whole number of days within the available balance.

Returns:
    The saved LeaveRecord including its generated request ID.

Raises:
    ValueError: With a user-safe message if any rule fails (nothing is saved).
'''

        return leave.submit(employee_id, leave_type, start_date, days)

    return ToolRegistry([search_policy, get_leave_balance, get_leave_status, list_leave_requests, resolve_date, validate_leave_request, submit_leave_request])

