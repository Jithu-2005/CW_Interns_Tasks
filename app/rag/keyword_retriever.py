"""BM25 lexical retrieval over the same policy chunks as Chroma."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from rank_bm25 import BM25Okapi

from app.rag.schemas import RetrievedChunk

_TOKEN = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*")


def tokenize_policy_text(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN.findall(text.lower()):
        tokens.append(match)
        tokens.extend(part for part in re.split(r"[-_]", match) if part != match)
    return tokens


class PolicyBm25Retriever:
    def __init__(self, chunks: Iterable[RetrievedChunk]) -> None:
        self.chunks = list(chunks)
        self._positions = {chunk.chunk_id: index for index, chunk in enumerate(self.chunks)}
        self._index = BM25Okapi([tokenize_policy_text(chunk.text) for chunk in self.chunks]) if self.chunks else None

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        if self._index is None:
            return []
        query_tokens = tokenize_policy_text(query)
        if not query_tokens:
            return []
        allowed = [i for i, chunk in enumerate(self.chunks) if _matches(chunk.metadata, where)]
        if not allowed:
            return []
        scores = self._index.get_scores(query_tokens)
        query_terms = set(query_tokens)
        ranked = sorted(allowed, key=lambda index: (-float(scores[index]), self.chunks[index].chunk_id))
        return [
            RetrievedChunk(
                chunk_id=self.chunks[index].chunk_id,
                text=self.chunks[index].text,
                metadata=self.chunks[index].metadata,
                sparse_rank=rank,
            )
            for rank, index in enumerate(
                [i for i in ranked if query_terms.intersection(tokenize_policy_text(self.chunks[i].text))][:top_k],
                start=1,
            )
        ]


def _matches(metadata: dict[str, Any], where: dict[str, Any] | None) -> bool:
    if not where:
        return True
    if "$and" in where:
        return all(_matches(metadata, clause) for clause in where["$and"])
    if "$or" in where:
        return any(_matches(metadata, clause) for clause in where["$or"])
    for key, expected in where.items():
        actual = metadata.get(key)
        if isinstance(expected, dict):
            if "$eq" in expected and actual != expected["$eq"]:
                return False
            if "$in" in expected and actual not in expected["$in"]:
                return False
        elif actual != expected:
            return False
    return True
