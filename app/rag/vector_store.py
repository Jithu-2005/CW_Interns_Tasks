"""Persistent Chroma storage for policy chunks only."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.rag.embeddings import EMBEDDING_DIMENSION, MODEL_NAME
from app.rag.schemas import PolicyChunk, RetrievedChunk

COLLECTION_NAME = "hr_policy_chunks"


class ChromaPolicyStore:
    def __init__(self, path: Path | str = "data/rag/chroma") -> None:
        import chromadb

        self.path = str(path)
        self.client = chromadb.PersistentClient(path=self.path)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={
                "hnsw:space": "cosine",
                "embedding_model": MODEL_NAME,
                "embedding_dimension": EMBEDDING_DIMENSION,
            },
        )
        metadata = self.collection.metadata or {}
        if metadata.get("embedding_model") != MODEL_NAME or metadata.get("embedding_dimension") != EMBEDDING_DIMENSION:
            raise ValueError("Chroma collection uses an incompatible embedding model; rebuild it explicitly")

    def upsert(self, chunks: list[PolicyChunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("Each policy chunk must have exactly one embedding")
        for start in range(0, len(chunks), 64):
            batch = chunks[start : start + 64]
            self.collection.upsert(
                ids=[chunk.chunk_id for chunk in batch],
                documents=[chunk.text for chunk in batch],
                metadatas=[chunk.chroma_metadata() for chunk in batch],
                embeddings=vectors[start : start + len(batch)],
            )

    def delete_ids(self, ids: list[str]) -> None:
        for start in range(0, len(ids), 500):
            self.collection.delete(ids=ids[start : start + 500])

    def existing_ids(self, ids: list[str]) -> set[str]:
        if not ids:
            return set()
        found = self.collection.get(ids=ids, include=[])
        return set(found.get("ids", []))

    def all_chunks(self) -> list[RetrievedChunk]:
        result = self.collection.get(include=["documents", "metadatas"])
        return [
            RetrievedChunk(chunk_id=chunk_id, text=text, metadata=metadata or {})
            for chunk_id, text, metadata in zip(
                result.get("ids", []), result.get("documents", []), result.get("metadatas", []), strict=True
            )
        ]

    def query(
        self,
        vector: list[float],
        *,
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        if self.collection.count() == 0:
            return []
        result = self.collection.query(
            query_embeddings=[vector],
            n_results=min(top_k, self.collection.count()),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        return [
            RetrievedChunk(chunk_id=cid, text=doc, metadata=meta or {}, dense_rank=rank, dense_distance=distance)
            for rank, (cid, doc, meta, distance) in enumerate(zip(ids, docs, metas, distances, strict=True), start=1)
        ]
