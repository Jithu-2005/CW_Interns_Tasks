"""Reciprocal Rank Fusion for dense and BM25 candidates."""

from __future__ import annotations

from collections.abc import Iterable

from app.rag.schemas import RetrievedChunk


def reciprocal_rank_fusion(
    rankings: Iterable[Iterable[RetrievedChunk]], *, rrf_constant: int = 60, top_k: int = 5
) -> list[RetrievedChunk]:
    if rrf_constant < 1 or top_k < 1:
        raise ValueError("rrf_constant and top_k must be positive")
    combined: dict[str, dict[str, object]] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            entry = combined.setdefault(
                chunk.chunk_id,
                {"chunk": chunk, "score": 0.0, "dense_rank": None, "sparse_rank": None},
            )
            entry["score"] = float(entry["score"]) + 1.0 / (rrf_constant + rank)
            if chunk.dense_rank is not None:
                entry["dense_rank"] = chunk.dense_rank
            if chunk.sparse_rank is not None:
                entry["sparse_rank"] = chunk.sparse_rank
    ordered = sorted(combined.values(), key=lambda entry: (-float(entry["score"]), entry["chunk"].chunk_id))
    result: list[RetrievedChunk] = []
    for entry in ordered[:top_k]:
        chunk = entry["chunk"]
        result.append(
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                metadata=chunk.metadata,
                dense_rank=entry["dense_rank"],
                sparse_rank=entry["sparse_rank"],
                fused_score=float(entry["score"]),
                dense_distance=chunk.dense_distance,
            )
        )
    return result
