"""Run retrieval metrics for the manually checked policy-question set."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from app.rag.embeddings import BgeEmbeddingService
from app.rag.hybrid_retriever import HybridPolicyRetriever
from app.rag.keyword_retriever import PolicyBm25Retriever
from app.rag.schemas import RetrievedChunk
from app.rag.vector_store import ChromaPolicyStore


def section_key(chunk: RetrievedChunk) -> str:
    document_id = str(chunk.metadata.get("document_id"))
    return f"{document_id}::{canonical_section_path(str(chunk.metadata.get('section_path')))}"


def canonical_section_path(section_path: str) -> str:
    """Use the H2 and leaf H3 when an earlier sibling H3 was inherited."""
    parts = [part.strip() for part in section_path.split(" > ") if part.strip()]
    if len(parts) <= 2:
        canonical = " > ".join(parts)
    else:
        canonical = " > ".join([parts[0], parts[-1]])
    return canonical.replace("4.3 Casual Leave (CL)", "4.3 Casual Leave")


def metrics_for(results: Iterable[RetrievedChunk], expected: set[str], top_k: int) -> dict[str, object]:
    ranked = list(results)
    found = {section_key(chunk) for chunk in ranked}
    normalized_expected = {
        label.rsplit("::", 1)[0] + "::" + canonical_section_path(label.rsplit("::", 1)[1])
        if "::" in label
        else canonical_section_path(label)
        for label in expected
    }
    relevant = found & normalized_expected
    missing = normalized_expected - found
    return {
        "precision_at_k": len(relevant) / top_k if top_k else 0.0,
        "recall_at_k": len(relevant) / len(expected) if expected else 0.0,
        "found_relevant_sections": sorted(relevant),
        "missing_relevant_sections": sorted(missing),
        "ranked_sections": [section_key(chunk) for chunk in ranked],
        "ranked_metadata": [
            {
                "chunk_id": chunk.chunk_id,
                "source_file": chunk.metadata.get("source_file"),
                "document_id": chunk.metadata.get("document_id"),
                "document_title": chunk.metadata.get("document_title"),
                "document_version": chunk.metadata.get("document_version"),
                "effective_date": chunk.metadata.get("effective_date"),
                "section_path": chunk.metadata.get("section_path"),
                "section_heading": chunk.metadata.get("section_heading"),
            }
            for chunk in ranked
        ],
    }


def _aggregate(method_results: list[dict[str, object]]) -> dict[str, float | int]:
    evaluated = len(method_results)
    if not evaluated:
        return {"questions": 0, "precision_at_k": 0.0, "recall_at_k": 0.0}
    return {
        "questions": evaluated,
        "precision_at_k": sum(float(row["precision_at_k"]) for row in method_results) / evaluated,
        "recall_at_k": sum(float(row["recall_at_k"]) for row in method_results) / evaluated,
    }


def evaluate(dataset: Path, *, top_k: int = 5) -> dict[str, object]:
    embedder = BgeEmbeddingService()
    store = ChromaPolicyStore()
    hybrid = HybridPolicyRetriever(store, embedder, dense_k=top_k, sparse_k=top_k, result_k=top_k)
    bm25 = PolicyBm25Retriever(store.all_chunks())

    per_question: list[dict[str, object]] = []
    unsupported: list[dict[str, object]] = []
    vector_rows: list[dict[str, object]] = []
    bm25_rows: list[dict[str, object]] = []
    hybrid_rows: list[dict[str, object]] = []

    for line in dataset.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        expected = set(item["relevant_sections"])
        if item.get("answerability") == "unsupported_exact_value":
            unsupported.append(
                {
                    "id": item["id"],
                    "question": item["question"],
                    "marked_answerability": item["answerability"],
                    "labeled_sections_are_not_treated_as_relevant": True,
                }
            )
            continue
        if not expected:
            unsupported.append(
                {
                    "id": item["id"],
                    "question": item["question"],
                    "marked_answerability": item.get("answerability"),
                    "labeled_sections_are_not_treated_as_relevant": True,
                }
            )
            continue

        question = item["question"]
        vector = store.query(embedder.embed_query(question), top_k=top_k)
        sparse = bm25.retrieve(question, top_k=top_k)
        merged = list(hybrid.retrieve(question).chunks)

        vector_metrics = metrics_for(vector, expected, top_k)
        bm25_metrics = metrics_for(sparse, expected, top_k)
        hybrid_metrics = metrics_for(merged, expected, top_k)
        vector_rows.append(vector_metrics)
        bm25_rows.append(bm25_metrics)
        hybrid_rows.append(hybrid_metrics)
        per_question.append(
            {
                "id": item["id"],
                "question": question,
                "expected_sections": sorted(expected),
                "vector": vector_metrics,
                "bm25": bm25_metrics,
                "hybrid_rrf": hybrid_metrics,
            }
        )

    return {
        "dataset": str(dataset),
        "k": top_k,
        "embedding_model": embedder.model_name,
        "embedding_dimension": embedder.dimension,
        "collection": store.collection.name,
        "collection_count": store.collection.count(),
        "answerable_questions": len(per_question),
        "unsupported_questions": len(unsupported),
        "methods": {
            "vector": _aggregate(vector_rows),
            "bm25": _aggregate(bm25_rows),
            "hybrid_rrf": _aggregate(hybrid_rows),
        },
        "unsupported": unsupported,
        "questions": per_question,
    }


def main() -> None:
    dataset = Path(__file__).resolve().parents[1] / "tests" / "evaluation" / "rag_questions.jsonl"
    output = Path(__file__).resolve().parents[1] / "data" / "rag" / "evaluation_results.json"
    result = evaluate(dataset)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
