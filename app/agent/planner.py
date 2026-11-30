"""LLM-based intent decomposition. The planner only *describes* what the user wants as structured
JSON; it never executes anything. All side effects happen in deterministic code afterwards."""
from __future__ import annotations

import json
import logging
from datetime import date

from app import observability
from app.agent.models import Plan, SessionState
from app.config import Settings
from app.llm import prompts
from app.llm.client import LLMClient

log = logging.getLogger("agent.planner")
observe = observability.observe


class Planner:
    """Turns one user message into a list of typed intents (the only LLM-based routing step)."""

    def __init__(self, llm: LLMClient, settings: Settings):
        """Keep the LLM client and settings."""
        self.llm, self.settings = llm, settings

    @observe(name="planner")
    def plan(self, message: str, state: SessionState, history: list[dict], today: date) -> Plan:
        """Classify a message into intents and extract raw slot text.

        Args:
            message: Latest user message (already trimmed and length-capped).
            state: Session snapshot. The known employee_id and pending draft are shown to the model
                so that "make it 2 days" is read as a modification.
            history: Last N messages (oldest first) for pronoun resolution.
            today: Injected date so the model sees the correct weekday.

        Returns:
            Plan(intents, employee_id). Unknown or malformed intents are already dropped by `Plan.from_llm`.

        Raises:
            LLMError: Groq unavailable. The orchestrator replies with `formatter.llm_down()`.
        """
        if state.draft:
            d = state.draft
            draft = json.dumps({
                "leave_type": d.leave_type, "start_date": d.start_date.isoformat() if d.start_date else None,
                "days": d.days, "status": "awaiting user confirmation" if d.awaiting_confirmation else "collecting details",
            })
        else:
            draft = "none"
        hist = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in history) or "(none)"
        data = self.llm.complete_json(
            name="planner-llm",
            system=prompts.PLANNER_SYSTEM.format(today=today.isoformat(), weekday=today.strftime("%A")),
            user=prompts.PLANNER_USER.format(
                employee_id=state.employee_id or "unknown", draft=draft, history=hist, message=message),
            model=self.settings.planner_model,
        )
        plan = Plan.from_llm(data)
        log.info("session=%s routing -> %s", state.session_id, [i.type for i in plan.intents])
        return plan