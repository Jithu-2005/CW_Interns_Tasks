'''Grounded policy Q&A: retrieve -> constrained LLM answer -> validated citations.'''

from __future__ import annotations
import logging
from dataclasses import dataclass, field
from app.agent.prompts import POLICY_QA_SYSTEM
from app.llm.base import LLMClient, LLMError
from app.rag.chunker import Chunk
from app.rag.retriever import HybridRetriever
from app.observability import record_retrieval
log = logging.getLogger(__name__)
NOT_FOUND_TEXT = "I couldn't find this in the HR knowledge base, so I can't answer it. I won't guess - please contact HR (hrops@company.internal) for this."

@dataclass
class PolicyAnswer:
    question: 'str'
    answerable: 'bool'
    text: 'str'
    sources: 'list[Chunk]' = field(default_factory=list)
    degraded: 'bool' = False
    retrieved_chunks: 'list[Chunk]' = field(default_factory=list)
    retrieval_scores: 'list[float]' = field(default_factory=list)

class PolicyQA:
    def __init__(self, retriever: HybridRetriever, llm: LLMClient, top_k: int=4) -> None:
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k

    def answer(self, question: str) -> PolicyAnswer:
        hits = self.retriever.search(question, top_k=self.top_k)
        retrieved_chunks = [{'chunk_id': chunk.chunk_id, 'source_file': chunk.source_file, 'section': chunk.section, 'retrieval_score': round(float(score), 4)} for chunk, score in hits]
        if not hits:
            record_retrieval(retrieved_chunks=[], answerable=False, degraded=False)
            return PolicyAnswer(question=question, answerable=False, text=NOT_FOUND_TEXT)
        chunks = [chunk for chunk, _ in hits]
        context = '\n\n'.join((f'[{chunk.chunk_id}] ({chunk.source_file} - {chunk.section})\n{chunk.text}' for chunk in chunks))
        user = f'Context passages:\n{context}\n\nQuestion: {question}\n\nReturn the JSON object now.'
        try:
            data = self.llm.complete_json(POLICY_QA_SYSTEM, user)
        except LLMError as exc:
            log.warning('RAG LLM unavailable: %s', exc)
            _
            score, _ = NOT_FOUND_TEXT, []
            result = None(question=None, answerable=None, text=None, sources=PolicyAnswer, degraded=question, retrieved_chunks=False, retrieval_scores=True)
            record_retrieval(retrieved_chunks=retrieved_chunks, answerable=False, degraded=True)
            return result
        answerable = bool(data.get('answerable'))
        text = str(data.get('answer') or '').strip()
        if not text:
            return PolicyAnswer(question=question, answerable=False, text=NOT_FOUND_TEXT, retrieved_chunks=chunks, retrieval_scores=[float(score) for _, score in hits])
        by_id = {chunk.chunk_id: chunk for chunk in chunks}
        used = [by_id[source_id] for source_id in data.get('sources') or [] if isinstance(source_id, str) if source_id in by_id]
        if answerable and not used:
            used = chunks[:1]
        result = PolicyAnswer(question=question, answerable=answerable, text=text, sources=used if answerable or used else [], degraded=False, retrieved_chunks=chunks, retrieval_scores=[float(score) for _, score in hits])
        record_retrieval(retrieved_chunks=retrieved_chunks, answerable=result.answerable, degraded=False)
        return result


# WARNING: Decompyle incomplete
