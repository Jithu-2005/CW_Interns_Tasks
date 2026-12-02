'''Dependency-free BM25 retriever (local, deterministic, no embeddings needed).'''

from __future__ import annotations
import math
import re
from collections import Counter
from app.rag.chunker import Chunk
STOPWORDS = frozenset('a an the and or but if of to in on at by for with from as is are was were be been being am do does did\n    can could should would will shall may might must i me my we our you your he she it its they their them this that\n    these those what which who whom how when where why there here about any some much many get got have has had not no\n    yes please tell know want need apply give'.split())
SYNONYMS = {'wfh': ['work', 'home'], 'overseas': ['abroad', 'international'], 'abroad': ['international'], 'salary': ['compensation', 'pay'], 'ceo': ['executive'], 'vacation': ['annual', 'leave'], 'paternity': ['secondary', 'caregiver'], 'maternity': ['primary', 'caregiver'], 'insurance': ['mediclaim', 'health'], 'reimbursement': ['reimburse', 'expense']}

def _stem(tok: str) -> str:
    if len(tok) > 4 and tok.endswith('ies'):
        return tok[:-3] + 'y'
    if len(tok) > 5 and tok.endswith('ing'):
        return tok[:-3]
    if len(tok) > 4 and tok.endswith('ed'):
        return tok[:-2]
    if len(tok) > 4 and tok.endswith(('ches', 'shes', 'sses', 'xes')):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith('s') and not tok.endswith('ss'):
        return tok[:-1]
    return tok

def tokenize(text: str, expand: bool=False) -> list[str]:
    raw = re.findall('[a-z0-9]+', text.lower())
    out = []
    for tok in raw:
        if tok in STOPWORDS:
            continue
        out.append(_stem(tok))
        if expand:
            out.extend((_stem(s) for s in SYNONYMS.get(tok, [])))
    return out

class BM25Retriever:
    def __init__(self, chunks: list[Chunk], k1: float=1.5, b: float=0.75) -> None:
        self.chunks = chunks
        self.k1, self.b = k1, b
        self._tfs = [Counter(tokenize(c.index_text)) for c in chunks]
        self._lens = [sum(tf.values()) for tf in self._tfs]
        self._avg = sum(self._lens) / len(self._lens) if self._lens else 0.0
        df = Counter()
        for tf in self._tfs:
            df.update(tf.keys())
        n = len(chunks)
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, top_k: int=4) -> list[tuple[Chunk, float]]:
        terms = set(tokenize(query, expand=True))
        scored = []
        for chunk, tf, length in zip(self.chunks, self._tfs, self._lens):
            score = 0.0
            for t in terms:
                f = tf.get(t, 0)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * length / (self._avg or 1))
                score += self._idf.get(t, 0.0) * f * (self.k1 + 1) / denom
            if score > 0:
                scored.append((chunk, score))
        scored.sort(key=(lambda x: x[1]), reverse=True)
        return scored[:top_k]


class HybridRetriever:
    '''
    Combines BM25 keyword retrieval and ChromaDB semantic retrieval
    using Reciprocal Rank Fusion (RRF).
    '''

    ''
    def __init__(self, bm25_retriever: BM25Retriever, vector_store, rrf_k: int=60):
        self.bm25 = bm25_retriever
        self.vector_store = vector_store
        self.rrf_k = rrf_k
        self.chunk_map = {chunk.chunk_id: chunk for chunk in bm25_retriever.chunks}

    def search(self, query: str, top_k: int=4) -> list[tuple[Chunk, float]]:
        candidate_k = max(top_k * 2, 10)
        bm25_results = self.bm25.search(query, top_k=candidate_k)
        vector_results = self.vector_store.search(query, top_k=candidate_k)
        fused_scores = {}
        for rank, (chunk, _) in enumerate(bm25_results, start=1):
            chunk_id = chunk.chunk_id
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)
        for rank, result in enumerate(vector_results, start=1):
            chunk_id = result['id']
            chunk = self.chunk_map.get(chunk_id)
            if chunk is not None:
                fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)
        ranked_results = sorted(fused_scores.items(), key=(lambda item: item[1]), reverse=True)
        return [(self.chunk_map[chunk_id], score) for chunk_id, score in ranked_results[:top_k]]


