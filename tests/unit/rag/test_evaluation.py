from app.rag.schemas import RetrievedChunk
from scripts.evaluate_rag import canonical_section_path, metrics_for


def test_metrics_identify_missing_sections_and_metadata():
    chunk = RetrievedChunk(
        "chunk-1",
        "Policy fact",
        {
            "source_file": "leave_policy.md",
            "document_id": "HR-POL-001",
            "document_title": "Leave Policy",
            "document_version": "4.2",
            "effective_date": "2026-01-01",
            "section_path": "4. Detailed Rules",
            "section_heading": "4. Detailed Rules",
        },
    )
    expected = {"HR-POL-001::4. Detailed Rules", "HR-POL-001::FAQ"}
    result = metrics_for([chunk], expected, top_k=5)

    assert result["precision_at_k"] == 1 / 5
    assert result["recall_at_k"] == 1 / 2
    assert result["missing_relevant_sections"] == ["HR-POL-001::FAQ"]
    assert result["ranked_metadata"][0]["source_file"] == "leave_policy.md"


def test_canonical_section_path_ignores_inherited_sibling_h3():
    assert canonical_section_path(
        "2. Domestic Business Travel > 2.1 Air & Rail Travel "
        "> 2.2 Domestic Accommodation Limits"
    ) == "2. Domestic Business Travel > 2.2 Domestic Accommodation Limits"
    assert canonical_section_path(
        "4. Detailed Rules by Leave Type > 4.1 Annual Leave (AL)"
        " > 4.3 Casual Leave (CL)"
    ) == "4. Detailed Rules by Leave Type > 4.3 Casual Leave"
