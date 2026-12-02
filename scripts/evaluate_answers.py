"""Evaluate grounded policy answers with DeepEval and the configured OpenRouter model."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path
from typing import Any, TypedDict
from uuid import uuid4

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, GEval
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams
from pydantic import BaseModel

from app.api.dependencies import create_rag_service
from app.core.config import Settings, get_settings
from app.llm.client import LLMClientProtocol
from app.llm.openrouter import OpenRouterClient
from app.observability import LangfuseClient, create_langfuse_client, observation
from scripts.evaluate_rag import canonical_section_path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "tests" / "evaluation" / "rag_questions.jsonl"
DEFAULT_OUTPUT = ROOT / "data" / "rag" / "deepeval_results.json"
_REFUSAL_SIGNALS = ("unavailable", "not published", "confidential", "cannot provide")


class MetricScore(TypedDict):
    score: float
    passed: bool


class OpenRouterJudge(DeepEvalBaseLLM):
    """Adapt the existing LLM provider to DeepEval's custom-model contract."""

    def __init__(self, client: LLMClientProtocol, model_name: str) -> None:
        self._client = client
        self._model_name = model_name
        super().__init__(model=model_name)

    def load_model(self) -> OpenRouterJudge:
        return self

    def generate(self, prompt: str, **kwargs: Any) -> str:
        schema = kwargs.pop("schema", None)
        if kwargs:
            raise TypeError("DeepEval supplied unsupported OpenRouter judge options.")
        system = "You are a neutral evaluator. Follow the evaluation instructions precisely."
        if schema is not None:
            if not isinstance(schema, type) or not issubclass(schema, BaseModel):
                raise ValueError("DeepEval supplied an unsupported OpenRouter judge schema.")
            result = self._client.complete_json_schema(
                system=system,
                prompt=prompt,
                schema=schema,
                max_tokens=4096,
            )
            return result.model_dump_json()
        return self._client.complete_text(
            system=system,
            prompt=prompt,
            max_tokens=1200,
        ).text

    async def a_generate(self, prompt: str, **kwargs: Any) -> str:
        return await asyncio.to_thread(self.generate, prompt, **kwargs)

    def get_model_name(self) -> str:
        return self._model_name


def build_test_case(
    *,
    name: str,
    question: str,
    expected_answer: str,
    actual_answer: str,
    retrieval_context: list[str],
) -> LLMTestCase:
    return LLMTestCase(
        name=name,
        input=question,
        actual_output=actual_answer,
        expected_output=expected_answer,
        context=retrieval_context,
        retrieval_context=retrieval_context,
    )


def _normalized_section(document_id: str, section_path: str) -> str:
    return f"{document_id}::{canonical_section_path(section_path)}"


def citations_match_expected(
    citations: list[dict[str, object]],
    expected_sections: list[str],
) -> bool:
    expected = {
        f"{label.rsplit('::', 1)[0]}::{canonical_section_path(label.rsplit('::', 1)[1])}"
        for label in expected_sections
        if "::" in label
    }
    cited = {
        _normalized_section(str(item["document_id"]), str(item["section_path"]))
        for item in citations
        if item.get("document_id") and item.get("section_path")
    }
    return bool(cited) and cited.issubset(expected)


def refusal_matches_expected(expected_answer: str, actual_answer: str) -> bool:
    if "unavailable" not in expected_answer.casefold():
        return True
    actual = re.sub(r"\s+", " ", actual_answer.casefold())
    return any(signal in actual for signal in _REFUSAL_SIGNALS)


def _score(metric: Any, test_case: LLMTestCase) -> MetricScore:
    metric.measure(test_case)
    if metric.score is None:
        raise RuntimeError(f"DeepEval metric {metric.__class__.__name__} returned no score.")
    score = float(metric.score)
    return {
        "score": score,
        "passed": score >= float(metric.threshold),
    }


def _publish_langfuse_scores(
    langfuse: LangfuseClient | None,
    *,
    metrics: dict[str, MetricScore],
    citation_correct: bool | None,
    refusal_correct: bool | None,
) -> None:
    if langfuse is None:
        return
    for metric_name, result in metrics.items():
        langfuse.score_current_trace(
            name=metric_name,
            value=result["score"],
            data_type="NUMERIC",
        )
    for metric_name, result in (
        ("citation_accuracy", citation_correct),
        ("refusal_accuracy", refusal_correct),
    ):
        if result is not None:
            langfuse.score_current_trace(
                name=metric_name,
                value=1.0 if result else 0.0,
                data_type="BOOLEAN",
            )


def evaluate_answers(
    dataset: Path,
    *,
    settings: Settings,
    limit: int | None = None,
) -> dict[str, object]:
    api_key = settings.openrouter_api_key or settings.llm_api_key
    if settings.llm_provider != "openrouter" or api_key is None or not settings.llm_model:
        raise RuntimeError(
            "Answer evaluation requires an OpenRouter provider, model, and API key."
        )

    questions = [
        json.loads(line)
        for line in dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit is not None:
        questions = questions[:limit]
    if not questions:
        raise ValueError("The evaluation dataset contains no questions.")
    if any(not item.get("expected_answer") for item in questions):
        raise ValueError("Every evaluation question must have a verified expected_answer.")

    langfuse = create_langfuse_client(settings)
    rag = create_rag_service(settings=settings, langfuse=langfuse)
    if rag.llm is None:
        raise RuntimeError("The RAG answer generator has no configured LLM.")
    judge_client = OpenRouterClient(
        api_key=api_key,
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )
    judge = OpenRouterJudge(judge_client, settings.llm_model)
    correctness = GEval(
        name="Answer correctness",
        criteria=(
            "Assess whether the actual answer is factually consistent with the expected "
            "answer and addresses the user's question. For unavailable facts, the answer "
            "must explicitly say the requested detail is unavailable or confidential."
        ),
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        model=judge,
        threshold=0.7,
        async_mode=False,
    )
    faithfulness = FaithfulnessMetric(model=judge, async_mode=False)
    relevancy = AnswerRelevancyMetric(model=judge, async_mode=False)

    evaluation_run_id = str(uuid4())
    rows: list[dict[str, object]] = []
    answerable_rows: list[dict[str, object]] = []
    unsupported_rows: list[dict[str, object]] = []
    for item in questions:
        case_id = str(item["id"])
        with observation(
            langfuse,
            name="deepeval.evaluate_case",
            as_type="chain",
            metadata={
                "evaluation_run_id": evaluation_run_id,
                "dataset": dataset.name,
                "case_id": case_id,
                "judge_model": settings.llm_model,
            },
        ):
            answer, evidence = rag.answer_with_evidence(item["question"])
            actual_answer = str(answer["assistant_message"])
            test_case = build_test_case(
                name=case_id,
                question=str(item["question"]),
                expected_answer=str(item["expected_answer"]),
                actual_answer=actual_answer,
                retrieval_context=[chunk.text for chunk in evidence.chunks],
            )
            citations = answer.get("citations", [])
            if not isinstance(citations, list):
                raise TypeError("RAG citations must be a list.")
            expected_sections = item.get("relevant_sections", [])
            unsupported = item.get("answerability") == "unsupported_exact_value"
            correctness_result = _score(correctness, test_case)
            refusal_correct = (
                bool(correctness_result["passed"])
                and refusal_matches_expected(str(item["expected_answer"]), actual_answer)
                if unsupported
                else None
            )
            citation_correct = (
                None
                if unsupported
                else citations_match_expected(citations, expected_sections)
            )
            metrics: dict[str, MetricScore] = {
                "answer_correctness": correctness_result,
            }
            row: dict[str, object] = {
                "id": item["id"],
                "answer_status": answer["status"],
                "citation_correct": citation_correct,
                "refusal_correct": refusal_correct,
                "metrics": metrics,
            }
            if not unsupported:
                metrics["faithfulness"] = _score(faithfulness, test_case)
                metrics["answer_relevancy"] = _score(relevancy, test_case)
                answerable_rows.append(row)
            else:
                unsupported_rows.append(row)
            _publish_langfuse_scores(
                langfuse,
                metrics=metrics,
                citation_correct=citation_correct,
                refusal_correct=refusal_correct,
            )
            rows.append(row)

    def mean_metric(metric_name: str, selected_rows: list[dict[str, object]]) -> float | None:
        scores = [
            float(row["metrics"][metric_name]["score"])
            for row in selected_rows
            if metric_name in row["metrics"]
        ]
        return sum(scores) / len(scores) if scores else None

    citation_rate = (
        sum(bool(row["citation_correct"]) for row in answerable_rows)
        / len(answerable_rows)
        if answerable_rows
        else None
    )
    refusal_rate = (
        sum(bool(row["refusal_correct"]) for row in unsupported_rows)
        / len(unsupported_rows)
        if unsupported_rows
        else None
    )
    report = {
        "dataset": str(dataset),
        "evaluation_run_id": evaluation_run_id,
        "judge_model": settings.llm_model,
        "cases": len(rows),
        "summary": {
            "answer_correctness": mean_metric("answer_correctness", rows),
            "faithfulness": mean_metric("faithfulness", answerable_rows),
            "answer_relevancy": mean_metric("answer_relevancy", answerable_rows),
            "citation_accuracy": citation_rate,
            "unsupported_cases": len(unsupported_rows),
            "refusal_accuracy": refusal_rate,
        },
        "results": rows,
    }
    if langfuse is not None:
        langfuse.flush()
    return report


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("--limit must be a positive integer.")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=_positive_int)
    args = parser.parse_args()

    report = evaluate_answers(args.dataset, settings=get_settings(), limit=args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
