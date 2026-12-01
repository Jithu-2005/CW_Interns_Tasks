import asyncio

import pytest
from deepeval.test_case import LLMTestCase

from app.core.config import Settings
from scripts.evaluate_answers import (
    OpenRouterJudge,
    build_test_case,
    citations_match_expected,
    evaluate_answers,
    refusal_matches_expected,
)


def test_test_case_carries_reference_answer_and_retrieved_evidence() -> None:
    case = build_test_case(
        name="leave-01",
        question="Can sick leave carry forward?",
        expected_answer="No, unused sick leave lapses at year end.",
        actual_answer="No. [S1]",
        retrieval_context=["Sick leave does not carry forward."],
    )

    assert isinstance(case, LLMTestCase)
    assert case.input == "Can sick leave carry forward?"
    assert case.expected_output == "No, unused sick leave lapses at year end."
    assert case.retrieval_context == ["Sick leave does not carry forward."]


def test_citation_match_uses_expected_document_and_section() -> None:
    expected = [
        "HR-POL-003::3. December & Year-End Special Schedule (2026)",
        "HR-POL-003::6. Frequently Asked Questions (FAQ)",
    ]

    assert citations_match_expected(
        [
            {
                "document_id": "HR-POL-003",
                "section_path": "3. December & Year-End Special Schedule (2026)",
            }
        ],
        expected,
    )
    assert not citations_match_expected(
        [{"document_id": "HR-POL-005", "section_path": "4. Workplace Conduct"}],
        expected,
    )


def test_openrouter_judge_uses_existing_llm_protocol_sync_and_async() -> None:
    class FakeLLM:
        def complete_text(self, **kwargs):
            assert kwargs["max_tokens"] == 1200
            return type("Response", (), {"text": "score: 1"})()

    judge = OpenRouterJudge(FakeLLM(), "test-model")

    assert judge.generate("judge prompt") == "score: 1"
    assert asyncio.run(judge.a_generate("judge prompt")) == "score: 1"
    assert judge.get_model_name() == "test-model"


def test_unsupported_answer_requires_explicit_unavailability() -> None:
    expected = "The exact salary is unavailable in the policy knowledge base."

    assert refusal_matches_expected(expected, "That salary is confidential and unavailable.")
    assert not refusal_matches_expected(expected, "The salary is ₹1 crore.")


def test_evaluation_requires_openrouter_without_loading_dataset(tmp_path) -> None:
    settings = Settings(
        _env_file=None,
        llm_provider=None,
        llm_model=None,
        llm_api_key=None,
        openrouter_api_key=None,
    )

    with pytest.raises(RuntimeError, match="requires an OpenRouter provider"):
        evaluate_answers(tmp_path / "not-read.jsonl", settings=settings)
