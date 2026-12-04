"""Lightweight CPU cross-encoder reranker for RAG candidate chunks."""

from __future__ import annotations

from typing import Any, Protocol, Sequence

from app.rag.schemas import RetrievedChunk

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker(Protocol):
    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]: ...


class CrossEncoderReranker:
    """CPU-compatible cross-encoder reranker using sentence-transformers."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        *,
        batch_size: int = 10,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.batch_size = batch_size
        self._model: Any = CrossEncoder(model_name, device="cpu")

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not chunks or top_k < 1:
            return []
        pairs = [(query, chunk.text) for chunk in chunks]
        scores = self._model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        scored = sorted(
            zip(chunks, scores, strict=True),
            key=lambda item: float(item[1]),
            reverse=True,
        )
        return [chunk for chunk, _ in scored[:top_k]]
