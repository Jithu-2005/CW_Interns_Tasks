"""Dense Chroma + sparse BM25 retrieval with RRF fusion."""

from __future__ import annotations

from typing import Any, Protocol

from app.rag.fusion import reciprocal_rank_fusion
from app.rag.keyword_retriever import PolicyBm25Retriever
from app.rag.reranker import Reranker
from app.rag.schemas import EvidenceBundle, RetrievedChunk
from app.rag.vector_store import ChromaPolicyStore


class QueryEmbedder(Protocol):
    def embed_query(self, text: str) -> list[float]: ...


class HybridPolicyRetriever:
    def __init__(
        self,
        store: ChromaPolicyStore,
        embedder: QueryEmbedder,
        *,
        dense_k: int = 5,
        sparse_k: int = 5,
        result_k: int = 5,
        max_dense_distance: float = 0.55,
        reranker: Reranker | None = None,
        candidate_k: int | None = None,
    ) -> None:
        if not 0 <= max_dense_distance <= 2:
            raise ValueError("max_dense_distance must be between 0 and 2")
        self.store = store
        self.embedder = embedder
        self.dense_k = dense_k
        self.sparse_k = sparse_k
        self.result_k = result_k
        self.max_dense_distance = max_dense_distance
        self.reranker = reranker
        self.candidate_k = candidate_k
        self._bm25: PolicyBm25Retriever | None = None

    def retrieve(self, query: str, *, where: dict[str, Any] | None = None) -> EvidenceBundle:
        if not query.strip():
            return EvidenceBundle(query=query, chunks=())
        dense = self.store.query(self.embedder.embed_query(query), top_k=self.dense_k, where=where)
        dense = [chunk for chunk in dense if chunk.dense_distance is None or chunk.dense_distance <= self.max_dense_distance]
        if self._bm25 is None:
            self._bm25 = PolicyBm25Retriever(self.store.all_chunks())
        sparse = self._bm25.retrieve(query, top_k=self.sparse_k, where=where)
        fusion_k = self.candidate_k if (self.reranker is not None and self.candidate_k is not None) else self.result_k
        fused = reciprocal_rank_fusion([dense, sparse], top_k=fusion_k)
        if self.reranker is not None:
            fused = self.reranker.rerank(query, fused, top_k=self.result_k)
        labeled = tuple(
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                metadata=chunk.metadata,
                dense_rank=chunk.dense_rank,
                sparse_rank=chunk.sparse_rank,
                fused_score=chunk.fused_score,
                source_label=f"S{index}",
                dense_distance=chunk.dense_distance,
            )
            for index, chunk in enumerate(fused, start=1)
        )
        return EvidenceBundle(query=query, chunks=labeled)
