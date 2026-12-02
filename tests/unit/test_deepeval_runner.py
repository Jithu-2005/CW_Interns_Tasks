import asyncio
import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from deepeval.test_case import LLMTestCase
from pydantic import BaseModel, SecretStr, ValidationError

from app.core.config import Settings
import scripts.evaluate_answers as evaluation_runner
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


def test_openrouter_judge_uses_json_mode_and_validates_deepeval_schema() -> None:
    class Claims(BaseModel):
        claims: list[str]

    class FakeLLM:
        def __init__(self) -> None:
            self.result: dict[str, object] = {"claims": ["A verified fact."]}
            self.json_calls: list[dict[str, object]] = []

        def complete_json_schema(self, **kwargs):
            self.json_calls.append(kwargs)
            return kwargs["schema"].model_validate(self.result)

        def complete_text(self, **kwargs):
            raise AssertionError("Structured output must use JSON mode.")

    client = FakeLLM()
    judge = OpenRouterJudge(client, "test-model")

    result = judge.generate("claims prompt", schema=Claims)

    assert json.loads(result) == {"claims": ["A verified fact."]}
    assert client.json_calls[0]["prompt"] == "claims prompt"
    assert client.json_calls[0]["max_tokens"] == 4096

    client.result = {"unexpected": "shape"}
    with pytest.raises(ValidationError):
        judge.generate("claims prompt", schema=Claims)


def test_unsupported_answer_requires_explicit_unavailability() -> None:
    expected = "The exact salary is unavailable in the policy knowledge base."

    assert refusal_matches_expected(expected, "That salary is confidential and unavailable.")
    assert not refusal_matches_expected(expected, "The salary is ₹1 crore.")


def test_langfuse_scores_are_skipped_when_tracing_is_disabled() -> None:
    evaluation_runner._publish_langfuse_scores(
        None,
        metrics={"answer_correctness": {"score": 0.9, "passed": True}},
        citation_correct=True,
        refusal_correct=None,
    )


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


def test_evaluation_publishes_scores_on_case_traces(tmp_path, monkeypatch) -> None:
    class FakeLangfuse:
        def __init__(self) -> None:
            self.observations: list[dict[str, object]] = []
            self.scores: list[dict[str, object]] = []
            self.current_metadata: dict[str, object] | None = None
            self.flushed = False

        @contextmanager
        def start_as_current_observation(self, **kwargs):
            previous_metadata = self.current_metadata
            metadata = kwargs["metadata"]
            self.observations.append(kwargs)
            self.current_metadata = metadata
            try:
                yield None
            finally:
                self.current_metadata = previous_metadata

        def score_current_trace(
            self,
            *,
            name: str,
            value: float | str,
            data_type: str | None = None,
        ) -> None:
            assert self.current_metadata is not None
            self.scores.append(
                {
                    "case_id": self.current_metadata["case_id"],
                    "name": name,
                    "value": value,
                    "data_type": data_type,
                }
            )

        def flush(self) -> None:
            self.flushed = True

    class FakeMetric:
        def __init__(self, **kwargs) -> None:
            self.threshold = kwargs.get("threshold", 0.5)
            self.score = None

        def measure(self, _test_case) -> None:
            _ = _test_case
            self.score = 0.9

    class FakeRag:
        llm = object()

        def answer_with_evidence(self, question: str):
            if question == "unsupported":
                answer = {
                    "status": "unavailable",
                    "assistant_message": "This information is unavailable.",
                    "citations": [],
                }
            else:
                answer = {
                    "status": "completed",
                    "assistant_message": "A verified fact. [S1]",
                    "citations": [
                        {
                            "document_id": "HR-POL-001",
                            "section_path": "Policy Section",
                        }
                    ],
                }
            evidence = SimpleNamespace(
                chunks=[SimpleNamespace(text="A verified fact.")]
            )
            return answer, evidence

    dataset = tmp_path / "answers.jsonl"
    dataset.write_text(
        "\n".join(
            json.dumps(item)
            for item in (
                {
                    "id": "supported-01",
                    "question": "supported",
                    "expected_answer": "A verified fact.",
                    "relevant_sections": ["HR-POL-001::Policy Section"],
                },
                {
                    "id": "unsupported-01",
                    "question": "unsupported",
                    "expected_answer": "This information is unavailable.",
                    "relevant_sections": ["HR-POL-001::Policy Section"],
                    "answerability": "unsupported_exact_value",
                },
            )
        ),
        encoding="utf-8",
    )
    settings = Settings(
        _env_file=None,
        llm_provider="openrouter",
        llm_model="test-model",
        openrouter_api_key=SecretStr("test-key"),
    )
    langfuse = FakeLangfuse()
    monkeypatch.setattr(evaluation_runner, "create_langfuse_client", lambda _: langfuse)
    monkeypatch.setattr(
        evaluation_runner,
        "create_rag_service",
        lambda **_: FakeRag(),
    )
    monkeypatch.setattr(evaluation_runner, "OpenRouterClient", lambda **_: object())
    monkeypatch.setattr(evaluation_runner, "GEval", FakeMetric)
    monkeypatch.setattr(evaluation_runner, "FaithfulnessMetric", FakeMetric)
    monkeypatch.setattr(evaluation_runner, "AnswerRelevancyMetric", FakeMetric)

    report = evaluation_runner.evaluate_answers(dataset, settings=settings)

    assert report["evaluation_run_id"]
    assert langfuse.flushed
    assert len(langfuse.observations) == 2
    metadata = [observation["metadata"] for observation in langfuse.observations]
    assert [item["case_id"] for item in metadata] == [
        "supported-01",
        "unsupported-01",
    ]
    assert all(
        item["evaluation_run_id"] == report["evaluation_run_id"]
        and item["dataset"] == dataset.name
        and item["judge_model"] == "test-model"
        for item in metadata
    )
    assert all(
        set(item) == {"evaluation_run_id", "dataset", "case_id", "judge_model"}
        for item in metadata
    )

    scores_by_case = {
        case_id: {score["name"]: score for score in langfuse.scores if score["case_id"] == case_id}
        for case_id in ("supported-01", "unsupported-01")
    }
    assert set(scores_by_case["supported-01"]) == {
        "answer_correctness",
        "faithfulness",
        "answer_relevancy",
        "citation_accuracy",
    }
    assert set(scores_by_case["unsupported-01"]) == {
        "answer_correctness",
        "refusal_accuracy",
    }
    assert scores_by_case["supported-01"]["answer_correctness"]["value"] == 0.9
    assert scores_by_case["supported-01"]["citation_accuracy"]["data_type"] == "BOOLEAN"
    assert scores_by_case["unsupported-01"]["refusal_accuracy"]["value"] == 1.0
