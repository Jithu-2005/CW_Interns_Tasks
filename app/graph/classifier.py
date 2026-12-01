"""Deterministic provider-neutral intent classifier."""

from __future__ import annotations

from typing import Protocol
import json
import re
from pydantic import ValidationError

from app.graph.schemas import Intent, IntentList, IntentType, LeaveSlotExtraction
from app.llm.client import InvalidLLMOutputError, LLMClientProtocol


class IntentClassifierProtocol(Protocol):
    def classify(self, message: str) -> IntentList: ...


class DeterministicIntentClassifier:
    """Test and no-LLM implementation; not production LLM classification."""

    def classify(self, message: str) -> IntentList:
        text = message.lower()
        intents: list[Intent] = []
        sequence = 1

        policy_terms = (
            "policy", "carry", "holiday", "working from abroad",
            "work from abroad", "abroad", "wfh", "sick", "annual", "casual", "benefit", "travel",
            "expense", "ceo",
        )
        balance_terms = ("balance", "how many leave", "remaining leave", "leave left")
        status_terms = ("status", "request status", "leave request")
        apply_terms = ("apply for", "applying for", "apply leave", "book leave", "request leave")
        confirm_terms = ("confirm", "yes", "approve")
        modify_terms = ("actually", "make it", "change", "modify")
        cancel_terms = ("cancel", "stop", "discard")
        greeting_match = bool(
            re.fullmatch(
                r"[\s.,!?]*(?:hi|hello|hey|good morning|good afternoon|good evening)(?:\s+there)?[\s.,!?]*",
                text,
            )
        )

        policy_match = any(term in text for term in policy_terms)
        balance_match = any(term in text for term in balance_terms)
        status_match = any(term in text for term in status_terms)
        apply_match = any(term in text for term in apply_terms)
        confirm_match = any(term in text for term in confirm_terms)
        modify_match = any(term in text for term in modify_terms)
        cancel_match = any(term in text for term in cancel_terms)

        from app.graph.schemas import IntentType

        if greeting_match:
            intents.append(Intent(
                intent_id=f"intent-{sequence}",
                sequence=sequence,
                intent_type=IntentType.GREETING,
                text=message,
            ))
            sequence += 1
        elif cancel_match:
            intents.append(Intent(
                intent_id=f"intent-{sequence}",
                sequence=sequence,
                intent_type=IntentType.CANCEL_PENDING_LEAVE,
                text=message,
            ))
            sequence += 1
        elif modify_match:
            intents.append(Intent(
                intent_id=f"intent-{sequence}",
                sequence=sequence,
                intent_type=IntentType.MODIFY_PENDING_LEAVE,
                text=message,
            ))
            sequence += 1
        elif confirm_match:
            intents.append(Intent(
                intent_id=f"intent-{sequence}",
                sequence=sequence,
                intent_type=IntentType.CONFIRM_PENDING_LEAVE,
                text=message,
            ))
            sequence += 1
        elif apply_match:
            intents.append(Intent(
                intent_id=f"intent-{sequence}",
                sequence=sequence,
                intent_type=IntentType.APPLY_LEAVE,
                text=message,
            ))
            sequence += 1

        if policy_match and not apply_match:
            segments = [
                segment.strip()
                for segment in re.split(r"\s*(?:,|;|\band\b|\?)\s*", text)
                if segment.strip()
            ]
            if len(segments) == 1:
                segments = [text]
            for segment in segments:
                if any(term in segment for term in policy_terms):
                    intents.append(
                        Intent(
                            intent_id=f"intent-{sequence}",
                            sequence=sequence,
                            intent_type=IntentType.POLICY_QUESTION,
                            text=segment,
                        )
                    )
                    sequence += 1
        if balance_match:
            intents.append(
                Intent(
                    intent_id=f"intent-{sequence}",
                    sequence=sequence,
                    intent_type=IntentType.CHECK_LEAVE_BALANCE,
                    text="leave balance",
                )
            )
            sequence += 1
        if status_match:
            intents.append(
                Intent(
                    intent_id=f"intent-{sequence}",
                    sequence=sequence,
                    intent_type=IntentType.CHECK_LEAVE_STATUS,
                    text="leave request status",
                )
            )
            sequence += 1
        if not intents:
            intents.append(
                Intent(
                    intent_id="intent-1",
                    sequence=1,
                    intent_type=IntentType.UNSUPPORTED_ACTION,
                    text=message,
                )
            )
        return IntentList(intents=intents)


class OpenRouterIntentClassifier:
    """Production intent classifier adapter; never grants database write authority."""

    def __init__(self, client: LLMClientProtocol) -> None:
        self.client = client

    def classify(self, message: str) -> IntentList:
        system = (
            "Return exactly one JSON object and no other text, Markdown, or code fence. "
            "The required top-level key is \"intents\". "
            "Return only: {\"intents\":[{\"intent_id\":\"intent-1\",\"sequence\":1,"
            "\"intent_type\":\"POLICY_QUESTION\",\"text\":\"...\"}]}. "
            "Allowed intent_type values: POLICY_QUESTION, CHECK_LEAVE_BALANCE, "
            "CHECK_LEAVE_STATUS, APPLY_LEAVE, CONFIRM_PENDING_LEAVE, "
            "MODIFY_PENDING_LEAVE, CANCEL_PENDING_LEAVE, UNSUPPORTED_ACTION, GREETING. "
            "Split distinct policy questions into separate POLICY_QUESTION intents "
            "and classify unavailable policy facts such as CEO salary as POLICY_QUESTION "
            "so grounded retrieval can state that they are unavailable. "
            "Use UNSUPPORTED_ACTION only for requests outside HR policy and leave scope. "
            "Classify simple greetings as GREETING. "
            "Do not infer employee_id or perform actions. "
            "Return intents with stable intent_id values and sequence numbers."
        )
        prompt = json.dumps({"message": message}, ensure_ascii=False)
        last_error: Exception | None = None
        for _ in range(2):
            try:
                data = self.client.complete_json(
                    system=system,
                    prompt=prompt,
                    max_tokens=1200,
                )
                result = IntentList.model_validate(data)
                sequences = [intent.sequence for intent in result.intents]
                if not result.intents:
                    raise InvalidLLMOutputError("Intent classifier returned no intents")
                if sequences != sorted(sequences) or len(sequences) != len(set(sequences)):
                    raise InvalidLLMOutputError("Intent sequences must be unique and ordered")
                return result
            except (ValidationError, InvalidLLMOutputError) as exc:
                last_error = exc
        raise InvalidLLMOutputError("Intent classifier returned invalid structured output") from last_error

    def extract_leave_slots(self, message: str) -> LeaveSlotExtraction:
        system = (
            "Extract only leave_type, start_date, and days as JSON. "
            "leave_type must be annual, sick, or casual. "
            "start_date must be an ISO YYYY-MM-DD date or null. "
            "days must be a positive integer or null. "
            "Do not infer employee_id. Do not invent missing values."
        )
        data = self.client.complete_json(
            system=system,
            prompt=json.dumps({"message": message}, ensure_ascii=False),
            max_tokens=300,
        )
        try:
            return LeaveSlotExtraction.model_validate(data)
        except ValidationError as exc:
            raise InvalidLLMOutputError("Leave slot extraction is invalid") from exc
