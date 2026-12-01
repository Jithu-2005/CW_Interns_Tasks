"""Provider-neutral grounded-answer and refusal contract."""

from dataclasses import dataclass
import re

from app.rag.citation_validator import (
    build_citations,
    build_grounded_prompt,
    validate_answer_grounding,
    validate_citations,
)
from app.rag.schemas import EvidenceBundle, EvidenceSufficiency, GroundedAnswer

UNAVAILABLE_TEXT = "This information is unavailable in the supplied policy knowledge base."


@dataclass(frozen=True, slots=True)
class EvidenceSufficiencyPolicy:
    max_dense_distance: float = 0.55
    minimum_chunks: int = 1
    require_dense_signal: bool = False


def assess_evidence(
    evidence: EvidenceBundle,
    policy: EvidenceSufficiencyPolicy | None = None,
) -> EvidenceSufficiency:
    policy = policy or EvidenceSufficiencyPolicy()
    if policy.minimum_chunks < 1:
        raise ValueError("minimum_chunks must be at least 1")
    if not 0 <= policy.max_dense_distance <= 2:
        raise ValueError("max_dense_distance must be between 0 and 2")
    if not evidence.chunks:
        return EvidenceSufficiency(False, "No relevant policy evidence was retrieved.", 0)

    usable = [
        chunk
        for chunk in evidence.chunks
        if chunk.metadata.get("document_id") not in (None, "", "unknown")
        and chunk.metadata.get("document_title") not in (None, "", "unknown")
        and chunk.metadata.get("section_path") not in (None, "", "unknown")
        and chunk.metadata.get("source_file") not in (None, "", "unknown")
        and bool(chunk.text.strip())
    ]
    usable = [
        chunk
        for chunk in usable
        if chunk.dense_distance is None
        or chunk.dense_distance <= policy.max_dense_distance
    ]
    if len(usable) < policy.minimum_chunks:
        return EvidenceSufficiency(
            False,
            "Retrieved evidence is insufficient or outside the configured relevance threshold.",
            len(usable),
        )
    if policy.require_dense_signal and not any(
        chunk.dense_distance is not None for chunk in usable
    ):
        return EvidenceSufficiency(
            False,
            "No calibrated dense-retrieval signal is available.",
            len(usable),
        )
    if _detect_conflict(usable):
        return EvidenceSufficiency(
            False,
            "Retrieved policy evidence contains conflicting statements.",
            len(usable),
            conflicting=True,
        )
    return EvidenceSufficiency(True, "Evidence is sufficient for a grounded response.", len(usable))


def generate_grounded_answer(
    evidence: EvidenceBundle,
    *,
    draft_answer: str | None = None,
    policy: EvidenceSufficiencyPolicy | None = None,
    minimum_overlap: float = 0.60,
) -> GroundedAnswer:
    """Validate evidence and an optional provider-generated draft without making LLM calls."""
    assessment = assess_evidence(evidence, policy)
    if not assessment.sufficient:
        return GroundedAnswer("unavailable", UNAVAILABLE_TEXT, (), assessment.reason)
    if draft_answer is None or not draft_answer.strip():
        return GroundedAnswer(
            "unavailable",
            UNAVAILABLE_TEXT,
            (),
            "No answer draft was supplied for evidence validation.",
        )

    citation_validation = validate_citations(draft_answer, evidence)
    if not citation_validation.valid:
        reason = "Answer citations or source metadata are invalid."
        if citation_validation.unknown_labels:
            reason = "Answer contains citations not present in retrieved evidence."
        elif citation_validation.missing_citation:
            reason = "Answer is missing a citation to retrieved evidence."
        return GroundedAnswer("unavailable", UNAVAILABLE_TEXT, (), reason)
    if not validate_answer_grounding(
        draft_answer,
        evidence,
        minimum_overlap=minimum_overlap,
    ):
        return GroundedAnswer(
            "unavailable",
            UNAVAILABLE_TEXT,
            (),
            "Answer text is not sufficiently supported by the cited evidence.",
        )

    citations = build_citations(draft_answer, evidence)
    if not citations:
        return GroundedAnswer(
            "unavailable",
            UNAVAILABLE_TEXT,
            (),
            "No verifiable source citation could be constructed.",
        )
    return GroundedAnswer(
        "answered",
        draft_answer.strip(),
        citations,
        assessment.reason,
    )


_NEGATIVE = re.compile(
    r"\b(cannot|can['’]?t|does not|do not|not permitted|not allowed|prohibited|may not)\b",
    re.IGNORECASE,
)
_POSITIVE = re.compile(
    r"\b(allowed|permitted|can|may|eligible|required)\b",
    re.IGNORECASE,
)


def _detect_conflict(chunks: list) -> bool:
    stop = {
        "the", "and", "for", "with", "from", "that", "this", "policy",
    }

    def terms(text: str) -> set[str]:
        return {
            term
            for term in re.findall(r"[a-z0-9][a-z0-9._-]*", text.lower())
            if len(term) >= 4 and term not in stop
        }

    for index, left in enumerate(chunks):
        left_terms = terms(left.text)
        for right in chunks[index + 1 :]:
            right_terms = terms(right.text)
            union = left_terms | right_terms
            overlap = len(left_terms & right_terms) / len(union) if union else 0.0
            if overlap < 0.35:
                continue
            left_negative = bool(_NEGATIVE.search(left.text))
            right_negative = bool(_NEGATIVE.search(right.text))
            left_positive = bool(_POSITIVE.search(left.text))
            right_positive = bool(_POSITIVE.search(right.text))
            if left_negative != right_negative and (left_positive or right_positive):
                return True
    return False


__all__ = [
    "EvidenceSufficiencyPolicy",
    "UNAVAILABLE_TEXT",
    "assess_evidence",
    "generate_grounded_answer",
    "build_grounded_prompt",
]
