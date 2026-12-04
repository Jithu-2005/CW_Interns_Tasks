"""Run retrieval metrics for the manually checked policy-question set."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Iterable

from app.rag.embeddings import BgeEmbeddingService
from app.rag.hybrid_retriever import HybridPolicyRetriever
from app.rag.keyword_retriever import PolicyBm25Retriever
from app.rag.reranker import CrossEncoderReranker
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
    return (
        canonical.replace("4.2 Sick Leave (SL)", "4.2 Sick Leave")
        .replace("4.3 Casual Leave (CL)", "4.3 Casual Leave")
    )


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


def compare_top_k(
    dataset: Path,
    k_values: tuple[int, ...] = (3, 4, 5),
) -> dict[str, object]:
    """Compare vector, BM25, and hybrid RRF retrieval across multiple top_k values."""
    configurations: list[dict[str, object]] = []
    runs_by_k: dict[str, dict[str, object]] = {}
    for k in k_values:
        result = evaluate(dataset, top_k=k)
        runs_by_k[str(k)] = result
        methods = result["methods"]
        for method_name in ("vector", "bm25", "hybrid_rrf"):
            metrics = methods[method_name]
            configurations.append(
                {
                    "top_k": k,
                    "method": method_name,
                    "questions": metrics["questions"],
                    "precision_at_k": metrics["precision_at_k"],
                    "recall_at_k": metrics["recall_at_k"],
                }
            )
    return {
        "dataset": str(dataset),
        "k_values": list(k_values),
        "configurations": configurations,
        "runs": runs_by_k,
    }


def evaluate_reranker_experiment(
    dataset: Path,
    *,
    candidate_k: int = 10,
    top_k: int = 3,
) -> dict[str, object]:
    """Compare baseline Hybrid RRF against RRF (top candidate_k) + CrossEncoder reranker (top_k)."""
    embedder = BgeEmbeddingService()
    store = ChromaPolicyStore()
    reranker = CrossEncoderReranker()
    baseline_k3 = HybridPolicyRetriever(store, embedder, dense_k=3, sparse_k=3, result_k=3)
    baseline_k5 = HybridPolicyRetriever(store, embedder, dense_k=5, sparse_k=5, result_k=5)
    reranked = HybridPolicyRetriever(
        store,
        embedder,
        dense_k=candidate_k,
        sparse_k=candidate_k,
        result_k=top_k,
        reranker=reranker,
        candidate_k=candidate_k,
    )

    rows_k3: list[dict[str, object]] = []
    rows_k5: list[dict[str, object]] = []
    rows_reranked: list[dict[str, object]] = []
    latencies_k3: list[float] = []
    latencies_k5: list[float] = []
    latencies_reranked: list[float] = []

    for line in dataset.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        expected = set(item["relevant_sections"])
        if item.get("answerability") == "unsupported_exact_value" or not expected:
            continue
        question = item["question"]

        t0 = time.perf_counter()
        res_k3 = list(baseline_k3.retrieve(question).chunks)
        latencies_k3.append((time.perf_counter() - t0) * 1000)
        rows_k3.append(metrics_for(res_k3, expected, 3))

        t0 = time.perf_counter()
        res_k5 = list(baseline_k5.retrieve(question).chunks)
        latencies_k5.append((time.perf_counter() - t0) * 1000)
        rows_k5.append(metrics_for(res_k5, expected, 5))

        t0 = time.perf_counter()
        res_reranked = list(reranked.retrieve(question).chunks)
        latencies_reranked.append((time.perf_counter() - t0) * 1000)
        rows_reranked.append(metrics_for(res_reranked, expected, top_k))

    def _summarize(rows: list[dict[str, object]], latencies: list[float]) -> dict[str, float | int]:
        agg = _aggregate(rows)
        agg["avg_latency_ms"] = sum(latencies) / len(latencies) if latencies else 0.0
        return agg

    return {
        "dataset": str(dataset),
        "reranker_model": reranker.model_name,
        "candidate_k": candidate_k,
        "top_k": top_k,
        "configurations": {
            "baseline_hybrid_rrf_k3": _summarize(rows_k3, latencies_k3),
            "baseline_hybrid_rrf_k5": _summarize(rows_k5, latencies_k5),
            "hybrid_rrf_reranked_k3": _summarize(rows_reranked, latencies_reranked),
        },
    }


def compare_reranker_pools(
    dataset: Path,
    *,
    candidate_ks: tuple[int, ...] = (10, 15, 20),
    top_k: int = 3,
) -> dict[str, object]:
    """Compare Hybrid RRF top-k baseline against reranked candidate pools (10, 15, 20 -> top 3)."""
    embedder = BgeEmbeddingService()
    store = ChromaPolicyStore()
    reranker = CrossEncoderReranker()
    baseline = HybridPolicyRetriever(store, embedder, dense_k=top_k, sparse_k=top_k, result_k=top_k)
    pool_retrievers = {
        ck: HybridPolicyRetriever(
            store,
            embedder,
            dense_k=ck,
            sparse_k=ck,
            result_k=top_k,
            reranker=reranker,
            candidate_k=ck,
        )
        for ck in candidate_ks
    }

    rows_by_cfg: dict[str, list[dict[str, object]]] = {"baseline_hybrid_rrf_k3": []}
    latencies_by_cfg: dict[str, list[float]] = {"baseline_hybrid_rrf_k3": []}
    for ck in candidate_ks:
        key = f"hybrid_rrf_reranked_k{top_k}_pool_{ck}"
        rows_by_cfg[key] = []
        latencies_by_cfg[key] = []

    for line in dataset.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        expected = set(item["relevant_sections"])
        if item.get("answerability") == "unsupported_exact_value" or not expected:
            continue
        question = item["question"]

        t0 = time.perf_counter()
        base_res = list(baseline.retrieve(question).chunks)
        latencies_by_cfg["baseline_hybrid_rrf_k3"].append((time.perf_counter() - t0) * 1000)
        rows_by_cfg["baseline_hybrid_rrf_k3"].append(metrics_for(base_res, expected, top_k))

        for ck, retriever in pool_retrievers.items():
            key = f"hybrid_rrf_reranked_k{top_k}_pool_{ck}"
            t0 = time.perf_counter()
            res = list(retriever.retrieve(question).chunks)
            latencies_by_cfg[key].append((time.perf_counter() - t0) * 1000)
            rows_by_cfg[key].append(metrics_for(res, expected, top_k))

    configurations: dict[str, dict[str, float | int]] = {}
    for key, rows in rows_by_cfg.items():
        agg = _aggregate(rows)
        lats = latencies_by_cfg[key]
        agg["avg_latency_ms"] = sum(lats) / len(lats) if lats else 0.0
        configurations[key] = agg

    return {
        "dataset": str(dataset),
        "reranker_model": reranker.model_name,
        "candidate_ks": list(candidate_ks),
        "top_k": top_k,
        "configurations": configurations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerank", action="store_true", help="Run the reranker experiment.")
    parser.add_argument(
        "--rerank-pools",
        action="store_true",
        help="Compare reranker candidate pools (10, 15, 20 -> top 3) against Hybrid RRF top-3.",
    )
    args = parser.parse_args()

    dataset = Path(__file__).resolve().parents[1] / "tests" / "evaluation" / "rag_questions.jsonl"
    if args.rerank_pools:
        output = Path(__file__).resolve().parents[1] / "data" / "rag" / "reranker_pool_comparison.json"
        report = compare_reranker_pools(dataset, candidate_ks=(10, 15, 20), top_k=3)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(report["configurations"], indent=2, sort_keys=True))
        return
    if args.rerank:
        output = Path(__file__).resolve().parents[1] / "data" / "rag" / "reranker_experiment.json"
        report = evaluate_reranker_experiment(dataset)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(report["configurations"], indent=2, sort_keys=True))
        return

    output = Path(__file__).resolve().parents[1] / "data" / "rag" / "evaluation_comparison.json"
    comparison = compare_top_k(dataset, (3, 4, 5))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(comparison["configurations"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
