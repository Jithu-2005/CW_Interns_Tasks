from pathlib import Path

from app.rag.schemas import RetrievedChunk
from scripts import evaluate_rag
from scripts.evaluate_rag import canonical_section_path, compare_top_k, metrics_for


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
        "4. Detailed Rules by Leave Type > 4.2 Sick Leave (SL)"
    ) == "4. Detailed Rules by Leave Type > 4.2 Sick Leave"
    assert canonical_section_path(
        "4. Detailed Rules by Leave Type > 4.1 Annual Leave (AL)"
        " > 4.3 Casual Leave (CL)"
    ) == "4. Detailed Rules by Leave Type > 4.3 Casual Leave"


def test_compare_top_k_returns_all_nine_configurations(monkeypatch):
    def fake_evaluate(dataset: Path, *, top_k: int = 5) -> dict[str, object]:
        return {
            "dataset": str(dataset),
            "k": top_k,
            "methods": {
                "vector": {"questions": 22, "precision_at_k": 0.2 * top_k, "recall_at_k": 0.1 * top_k},
                "bm25": {"questions": 22, "precision_at_k": 0.15 * top_k, "recall_at_k": 0.12 * top_k},
                "hybrid_rrf": {"questions": 22, "precision_at_k": 0.25 * top_k, "recall_at_k": 0.18 * top_k},
            },
        }

    monkeypatch.setattr(evaluate_rag, "evaluate", fake_evaluate)
    report = compare_top_k(Path("tests/evaluation/rag_questions.jsonl"), (3, 4, 5))

    assert report["k_values"] == [3, 4, 5]
    configs = report["configurations"]
    assert len(configs) == 9
    assert [(c["top_k"], c["method"]) for c in configs] == [
        (3, "vector"),
        (3, "bm25"),
        (3, "hybrid_rrf"),
        (4, "vector"),
        (4, "bm25"),
        (4, "hybrid_rrf"),
        (5, "vector"),
        (5, "bm25"),
        (5, "hybrid_rrf"),
    ]
    assert all("precision_at_k" in c and "recall_at_k" in c for c in configs)
