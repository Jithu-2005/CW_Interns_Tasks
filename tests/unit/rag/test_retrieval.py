from app.rag.citation_validator import build_grounded_prompt, validate_citations
from app.rag.answer_generator import (
    EvidenceSufficiencyPolicy,
    UNAVAILABLE_TEXT,
    assess_evidence,
    generate_grounded_answer,
)
from app.rag.fusion import reciprocal_rank_fusion
from app.rag.keyword_retriever import PolicyBm25Retriever, tokenize_policy_text
from app.rag.schemas import EvidenceBundle, RetrievedChunk


def _chunk(identifier: str, text: str, *, dense: int | None = None, sparse: int | None = None) -> RetrievedChunk:
    return RetrievedChunk(identifier, text, {"document_id": "HR-POL-001", "section_path": "1. Rules"}, dense_rank=dense, sparse_rank=sparse)


def test_policy_tokenizer_preserves_policy_terms_and_codes():
    tokens = tokenize_policy_text("PENDING_MEDICAL_DOC_REVIEW HR-POL-001 WFH")
    assert "pending_medical_doc_review" in tokens
    assert "hr-pol-001" in tokens
    assert "medical" in tokens and "doc" in tokens


def test_bm25_retrieval_obeys_document_filter():
    chunks = [
        RetrievedChunk("a", "Sick leave carry forward HR-POL-001", {"document_id": "HR-POL-001"}),
        RetrievedChunk("b", "Sick leave carry forward HR-POL-002", {"document_id": "HR-POL-002"}),
    ]
    found = PolicyBm25Retriever(chunks).retrieve("sick leave carry forward", where={"document_id": "HR-POL-001"})
    assert [chunk.chunk_id for chunk in found] == ["a"]


def test_rrf_deduplicates_and_combines_ranks():
    result = reciprocal_rank_fusion(
        [[_chunk("a", "a", dense=1), _chunk("b", "b", dense=2)], [_chunk("b", "b", sparse=1)]],
        top_k=5,
    )
    assert [chunk.chunk_id for chunk in result] == ["b", "a"]
    assert result[0].dense_rank == 2 and result[0].sparse_rank == 1


def test_citation_validation_rejects_unknown_labels_and_builds_grounded_prompt():
    chunk = RetrievedChunk(
        "a",
        "Policy fact",
        {
            "document_title": "Leave",
            "section_path": "1. Rules",
            "document_id": "HR-POL-001",
            "document_version": "4.2",
            "source_file": "leave_policy.md",
        },
        source_label="S1",
    )
    evidence = EvidenceBundle("Question?", (chunk,))
    assert validate_citations("Fact [S1]", evidence).valid
    invalid = validate_citations("Fact [S2]", evidence)
    assert not invalid.valid and invalid.unknown_labels == ("S2",)
    assert "only with facts supported" in build_grounded_prompt(evidence)


def test_empty_evidence_prompt_requests_unavailable_response():
    assert "unavailable" in build_grounded_prompt(EvidenceBundle("Question", ()))


def test_grounded_prompt_requires_exact_retrieved_labels_and_unavailable_refusal():
    evidence = _policy_evidence()
    prompt = build_grounded_prompt(evidence)
    assert "exact labels [S1], [S2]" in prompt
    assert "Do not add facts" in prompt
    assert "unavailable in the supplied policy knowledge base" in prompt


def test_unrelated_sick_and_annual_policy_chunks_are_not_conflicting():
    evidence = EvidenceBundle(
        "Can unused sick leave carry forward?",
        (
            RetrievedChunk(
                "sick",
                "Sick Leave has no carry-forward and unused days lapse on December 31.",
                {
                    "document_title": "Leave",
                    "section_path": "4.2 Sick Leave",
                    "document_id": "HR-POL-001",
                    "source_file": "leave_policy.md",
                },
                source_label="S1",
                dense_distance=0.20,
            ),
            RetrievedChunk(
                "annual",
                "Annual Leave allows carry-forward of up to 6 unused days.",
                {
                    "document_title": "Leave",
                    "section_path": "4.1 Annual Leave",
                    "document_id": "HR-POL-001",
                    "source_file": "leave_policy.md",
                },
                source_label="S2",
                dense_distance=0.25,
            ),
        ),
    )
    result = generate_grounded_answer(
        evidence,
        draft_answer=(
            "Unused Sick Leave cannot carry forward [S1]. "
            "Annual Leave allows carry-forward of up to 6 unused days [S2]."
        ),
    )
    assert result.status == "answered"


def _policy_evidence(text: str = "Sick leave is 10 working days.") -> EvidenceBundle:
    chunk = RetrievedChunk(
        "a",
        text,
        {
            "document_title": "Enterprise Leave & Time-Off Policy Manual",
            "section_path": "4. Detailed Rules by Leave Type > 4.2 Sick Leave",
            "document_id": "HR-POL-001",
            "document_version": "4.2",
            "effective_date": "2026-01-01",
            "source_file": "leave_policy.md",
        },
        source_label="S1",
        dense_distance=0.20,
    )
    return EvidenceBundle("How many sick leave days are available?", (chunk,))


def test_grounded_answer_accepts_supported_cited_draft():
    evidence = _policy_evidence()
    result = generate_grounded_answer(
        evidence,
        draft_answer="Sick leave is 10 working days [S1].",
    )
    assert result.status == "answered"
    assert len(result.citations) == 1
    assert result.citations[0].document_title == "Enterprise Leave & Time-Off Policy Manual"
    assert result.citations[0].source_file == "leave_policy.md"


def test_grounded_answer_rejects_valid_label_with_unrelated_claim():
    evidence = _policy_evidence()
    result = generate_grounded_answer(
        evidence,
        draft_answer="The CEO earns 10 million rupees [S1].",
    )
    assert result.status == "unavailable"
    assert result.answer_text == UNAVAILABLE_TEXT


def test_grounded_answer_rejects_unknown_citation():
    evidence = _policy_evidence()
    result = generate_grounded_answer(
        evidence,
        draft_answer="Sick leave is 10 working days [S99].",
    )
    assert result.status == "unavailable"
    assert "not present" in result.evidence_reason


def test_empty_evidence_returns_controlled_unavailable():
    result = generate_grounded_answer(EvidenceBundle("Question", ()))
    assert result.status == "unavailable"
    assert result.answer_text == UNAVAILABLE_TEXT


def test_sufficiency_threshold_is_configurable_and_not_rrf_score():
    evidence = EvidenceBundle(
        "Question",
        tuple(
            RetrievedChunk(
                str(index),
                "Policy text",
                {
                    "document_title": "Leave",
                    "section_path": "Rules",
                    "document_id": "HR-POL-001",
                    "source_file": "leave_policy.md",
                },
                source_label=f"S{index + 1}",
                fused_score=1.0,
                dense_distance=0.80,
            )
            for index in range(2)
        ),
    )
    result = assess_evidence(
        evidence,
        EvidenceSufficiencyPolicy(max_dense_distance=0.55),
    )
    assert not result.sufficient
