"""Policy retrievers: ChromaDB + Qwen3-Embedding-0.6B (prod) and BM25 (fast offline fallback)."""
from __future__ import annotations

import hashlib
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional, Protocol

from app.rag.chunker import Chunk

log = logging.getLogger("rag.retriever")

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
    """One search result: a chunk and its relevance score."""

    chunk: Chunk
    score: float


class Retriever(Protocol):
    """Minimal retriever contract used by PolicyAnswerer."""

    def search(self, query: str, top_k: int = 4) -> list[Hit]:
        """Return up to `top_k` hits ordered by descending relevance score."""
        ...


class Embedder(Protocol):
    """Embedding interface used by ChromaRetriever (QwenEmbedder in prod, fake in tests)."""

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document texts for indexing."""
        ...

    def encode_query(self, query: str) -> list[float]:
        """Embed a single retrieval query."""
        ...


@lru_cache(maxsize=2)
def _load_sentence_transformer(model_name: str):
    """Load and cache a SentenceTransformer model once per process (float32 on CPU)."""
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    kwargs = {"dtype": torch.float32} if device == "cpu" else {}
    log.info("Loading embedding model %s on %s", model_name, device)
    try:
        return SentenceTransformer(model_name, device=device, model_kwargs=kwargs, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name, device=device, model_kwargs=kwargs)


class QwenEmbedder:
    """Qwen3-Embedding wrapper using instruction-aware query prompts and unit normalization."""

    def __init__(self, model_name: str = "Qwen/Qwen3-Embedding-0.6B"):
        """Store the model name; weights load lazily on first encode call."""
        self.model_name = model_name

    def _model(self):
        """Return the cached SentenceTransformer instance."""
        return _load_sentence_transformer(self.model_name)

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed policy chunk texts with L2 normalization."""
        embs = self._model().encode(texts, normalize_embeddings=True, batch_size=16, show_progress_bar=False)
        return embs.tolist()

    def encode_query(self, query: str) -> list[float]:
        """Embed a search query using Qwen3's retrieval `query` prompt."""
        emb = self._model().encode([query], prompt_name="query", normalize_embeddings=True, show_progress_bar=False)
        return emb[0].tolist()


def _kb_digest(model_name: str, chunks: list[Chunk]) -> str:
    """Compute a stable SHA-256 fingerprint of the model name and all chunk texts."""
    h = hashlib.sha256(model_name.encode("utf-8"))
    for c in chunks:
        h.update(f"\0{c.chunk_id}\0{c.heading}\0{c.text}".encode("utf-8"))
    return h.hexdigest()


class ChromaRetriever:
    """Persistent ChromaDB vector retriever backed by Qwen3 embeddings (cosine similarity)."""

    def __init__(
        self,
        chunks: list[Chunk],
        *,
        persist_dir: Optional[Path] = None,
        collection_name: str = "hr_policies",
        model_name: str = "Qwen/Qwen3-Embedding-0.6B",
        embedder: Optional[Embedder] = None,
        min_score: float = 0.50,
    ):
        """Index `chunks` into ChromaDB if not already up-to-date, skipping unchanged re-embeds.

        Args:
            chunks: Heading-scoped policy chunks.
            persist_dir: Directory for ChromaDB persistence, or None for in-memory EphemeralClient.
            collection_name: Chroma collection name.
            model_name: HuggingFace embedding model ID (recorded in collection fingerprint).
            embedder: Optional custom embedder (tests inject a lightweight deterministic fake).
            min_score: Cosine similarity floor used by PolicyAnswerer to reject unrelated queries.
        """
        import chromadb

        self.chunks = chunks
        self.min_score = min_score
        self._by_id = {c.chunk_id: c for c in chunks}
        self._embedder = embedder or QwenEmbedder(model_name)
        if persist_dir is None:
            self._client = chromadb.EphemeralClient()
        else:
            Path(persist_dir).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._collection = self._ensure_indexed(collection_name, model_name, chunks)

    def _ensure_indexed(self, collection_name: str, model_name: str, chunks: list[Chunk]):
        """Load the existing Chroma collection if its content hash matches, else rebuild it."""
        digest = _kb_digest(model_name, chunks)
        existing = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        if existing.count() == len(chunks) and (existing.metadata or {}).get("kb_hash") == digest:
            log.info("Chroma collection %r up-to-date (%d chunks)", collection_name, len(chunks))
            return existing

        self._client.delete_collection(collection_name)
        col = self._client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine", "kb_hash": digest},
        )
        if chunks:
            docs = [f"{c.heading}\n{c.text}" for c in chunks]
            embeddings = self._embedder.encode_documents(docs)
            col.upsert(
                ids=[c.chunk_id for c in chunks],
                embeddings=embeddings,
                documents=docs,
                metadatas=[
                    {"source": c.source, "doc_id": c.doc_id, "doc_title": c.doc_title, "heading": c.heading}
                    for c in chunks
                ],
            )
        log.info("Indexed %d chunks into Chroma collection %r", len(chunks), collection_name)
        return col

    def search(self, query: str, top_k: int = 4) -> list[Hit]:
        """Embed `query` and return the top `top_k` chunks ranked by cosine similarity."""
        if not self.chunks or not query.strip():
            return []
        q_emb = self._embedder.encode_query(query)
        res = self._collection.query(query_embeddings=[q_emb], n_results=min(top_k, len(self.chunks)))
        ids = (res.get("ids") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        hits: list[Hit] = []
        for cid, dist in zip(ids, dists):
            chunk = self._by_id.get(cid)
            if chunk is not None:
                hits.append(Hit(chunk, max(0.0, 1.0 - float(dist))))
        return hits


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
