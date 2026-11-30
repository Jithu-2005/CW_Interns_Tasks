"""Dependency-free BM25 retriever with light stemming.

Design choice: the corpus is ~35 KB / ~70 chunks of structured policy text. BM25 over
heading-boosted chunks is fast, deterministic, needs no model download, and is trivially testable.
`Retriever` is a small interface - swap in an embedding/Chroma implementation without touching
the agent (see README "Extending").
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from app.rag.chunker import Chunk

_STOP = set(
    "a an the and or of to in on for with is are was were be been do does did can could should would "
    "i me my we our you your it its this that these those what which who how when where why many much "
    "any some from at by as if about me us am has have had not no".split()
)
_SYNONYMS = {"overseas": "abroad international", "pto": "annual leave", "vacation": "annual leave",
             "wfh": "work home", "remote": "work home remote"}


def _stem(tok: str) -> str:
    """Strip one common English suffix (light stemming)."""
    for suf, rep in (("ies", "y"), ("ied", "y"), ("ations", ""), ("ation", ""), ("ings", ""), ("ing", ""),
                     ("es", ""), ("ed", ""), ("ly", ""), ("s", "")):
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            return tok[: -len(suf)] + rep
    return tok


def tokenize(text: str) -> list[str]:
    """Lower-case, expand synonyms, drop stop words and stem `text` into search terms."""
    toks = re.findall(r"[a-z0-9]+", text.lower())
    expanded: list[str] = []
    for t in toks:
        expanded.extend(_SYNONYMS.get(t, t).split())
    return [_stem(t) for t in expanded if t not in _STOP]


@dataclass(frozen=True)
class Hit:
    """One search result: a chunk and its BM25 score."""

    chunk: Chunk
    score: float


class BM25Retriever:
    """In-memory BM25 index over policy chunks (built once at start-up; immutable afterwards)."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.4, b: float = 0.75):
        """Build term frequencies and IDF weights for `chunks`."""
        self.chunks, self.k1, self.b = chunks, k1, b
        self._tf = [Counter(tokenize(f"{c.heading} {c.heading} {c.text}")) for c in chunks]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = sum(self._len) / max(len(chunks), 1)
        df: Counter = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(chunks)
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, top_k: int = 4) -> list[Hit]:
        """Rank chunks by BM25 relevance to `query`.

        Args:
            query: Natural-language question.
            top_k: Max hits returned.

        Returns:
            Hits sorted by score, highest first. Empty list means no chunk shares a term with the query.
        """
        q = tokenize(query)
        hits: list[Hit] = []
        for i, chunk in enumerate(self.chunks):
            score = 0.0
            for t in q:
                f = self._tf[i].get(t, 0)
                if f:
                    denom = f + self.k1 * (1 - self.b + self.b * self._len[i] / self._avg)
                    score += self._idf[t] * f * (self.k1 + 1) / denom
            if score > 0:
                hits.append(Hit(chunk, score))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]  
