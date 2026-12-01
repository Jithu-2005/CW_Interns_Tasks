"""Citation mapping and validation for grounded policy responses."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.rag.schemas import EvidenceBundle, PolicyCitation, RetrievedChunk

_LABEL = re.compile(r"\[(S\d+)\]")


@dataclass(frozen=True, slots=True)
class CitationValidation:
    valid: bool
    cited_labels: tuple[str, ...]
    unknown_labels: tuple[str, ...]
    missing_citation: bool
    metadata_valid: bool = True
    grounding_valid: bool = True


def validate_citations(answer: str, evidence: EvidenceBundle, *, require_citation: bool = True) -> CitationValidation:
    available = {chunk.source_label for chunk in evidence.chunks if chunk.source_label}
    mentioned = tuple(dict.fromkeys(_LABEL.findall(answer)))
    unknown = tuple(label for label in mentioned if label not in available)
    missing = require_citation and bool(answer.strip()) and bool(evidence.chunks) and not mentioned
    metadata_valid = all(_citation_metadata_valid(chunk) for chunk in evidence.chunks)
    return CitationValidation(
        not unknown and not missing and metadata_valid,
        mentioned,
        unknown,
        missing,
        metadata_valid,
    )


def _citation_metadata_valid(chunk: RetrievedChunk) -> bool:
    if not chunk.source_label:
        return True
    required = ("document_title", "document_id", "section_path", "source_file")
    return all(chunk.metadata.get(key) not in (None, "", "unknown") for key in required)


def citation_source_map(evidence: EvidenceBundle) -> dict[str, dict[str, str | int]]:
    return {
        chunk.source_label: chunk.metadata
        for chunk in evidence.chunks
        if chunk.source_label is not None
    }


def build_citations(answer: str, evidence: EvidenceBundle) -> tuple[PolicyCitation, ...]:
    validation = validate_citations(answer, evidence)
    if not validation.valid:
        return ()
    citations: list[PolicyCitation] = []
    for chunk in evidence.chunks:
        if chunk.source_label not in validation.cited_labels:
            continue
        metadata = chunk.metadata
        if not _citation_metadata_valid(chunk):
            continue
        citations.append(
            PolicyCitation(
                label=chunk.source_label,
                document_title=str(metadata["document_title"]),
                document_id=str(metadata["document_id"]),
                section_path=str(metadata["section_path"]),
                source_file=str(metadata["source_file"]),
                chunk_id=chunk.chunk_id,
            )
        )
    return tuple(citations)


_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "for", "to", "from", "with",
    "is", "are", "can", "may", "what", "which", "how", "does",
}


def validate_answer_grounding(
    answer: str,
    evidence: EvidenceBundle,
    *,
    minimum_overlap: float = 0.60,
) -> bool:
    """Conservative lexical support check; it is not a semantic fact verifier."""
    if not answer.strip():
        return False
    citations = validate_citations(answer, evidence)
    if not citations.valid:
        return False
    answer_terms = _significant_terms(_LABEL.sub("", answer))
    if not answer_terms:
        return False
    cited_chunks = [
        chunk
        for chunk in evidence.chunks
        if chunk.source_label in citations.cited_labels
    ]
    evidence_text = " ".join(chunk.text for chunk in cited_chunks)
    evidence_terms = _significant_terms(evidence_text)
    overlap = len(answer_terms & evidence_terms) / len(answer_terms)
    return overlap >= minimum_overlap


def _significant_terms(text: str) -> set[str]:
    return {
        term
        for term in re.findall(r"[a-z0-9][a-z0-9._-]*", text.lower())
        if len(term) >= 3 and term not in _STOPWORDS
    }


def build_grounded_prompt(evidence: EvidenceBundle) -> str:
    """Prepare evidence and safety instructions without choosing an LLM provider."""
    if not evidence.chunks:
        return "No relevant policy evidence was retrieved. State that the information is unavailable in the supplied policies."
    parts = [
        "Answer only with facts supported by the evidence below. Use exact labels [S1], [S2], and no other citation labels. Attach one retrieved label immediately after each factual policy claim. Do not add facts, names, dates, eligibility, amounts, or source metadata absent from the evidence. If the evidence is insufficient or conflicting, state: This information is unavailable in the supplied policy knowledge base.",
        f"Question: {evidence.query}",
        "Evidence:",
    ]
    for chunk in evidence.chunks:
        parts.append(
            f"[{chunk.source_label}] {chunk.metadata.get('document_title')} — "
            f"{chunk.metadata.get('section_path')} ({chunk.metadata.get('document_id')}, "
            f"version {chunk.metadata.get('document_version')})\n{chunk.text}"
        )
    return "\n\n".join(parts)
