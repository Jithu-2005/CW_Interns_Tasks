"""Grounded policy answering with enforced citations and explicit refusal."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from app import observability
from app.config import Settings
from app.llm import prompts
from app.llm.client import LLMClient
from app.rag.retriever import Retriever

log = logging.getLogger("rag.answerer")
observe = observability.observe


@dataclass
class PolicyAnswer:
    """Result of one policy question: text and citations, or a refusal."""

    question: str
    answerable: bool
    text: str = ""
    citations: list[str] = field(default_factory=list)


class PolicyAnswerer:
    """Grounded HR-policy Q&A over the knowledge base (vector/BM25 retrieval + one Groq call)."""

    def __init__(self, retriever: Retriever, llm: LLMClient, settings: Settings):
        """Keep the retriever, LLM client and settings."""
        self.retriever, self.llm, self.settings = retriever, llm, settings

    @observe(name="rag.answer")
    def answer(self, question: str) -> PolicyAnswer:
        """Tool `rag.answer`: answer one policy question strictly from the KB, with citations.

        Refusal layers (never fabricates):
          1. No chunk scores above the retriever's score floor -> refuse WITHOUT calling the LLM.
          2. The LLM returns `answerable: false` or empty text -> refuse.
          3. The LLM cites unknown source ids -> fall back to the top retrieved chunk, so an answer
             is never uncited.

        Args:
            question: One self-contained policy question (the planner splits compound messages).

        Returns:
            PolicyAnswer(question, answerable, text, citations). `citations` look like
            "leave_policy.md (HR-POL-001) - 4.2 Sick Leave (SL)".

        Raises:
            LLMError: If Groq is unreachable or returns invalid JSON after retries. The orchestrator
                turns this into a per-question "try again" message; other intents are unaffected.

        Side effects:
            None (read-only). One LLM call at most.
        """
        min_score = getattr(self.retriever, "min_score", self.settings.retrieval_min_score)
        hits = [h for h in self.retriever.search(question, self.settings.retrieval_top_k)
                if h.score >= min_score]
        top_score = round(hits[0].score, 4) if hits else 0.0
        observability.score_span("rag_top_score", top_score, data_type="NUMERIC")
        log.info("tool=rag.answer question=%r hits=%s", question, [(h.chunk.chunk_id, round(h.score, 2)) for h in hits])
        if not hits:  
            observability.score_span("rag_answerable", 0, data_type="BOOLEAN", comment="below score floor")
            observability.score_span("rag_citation_valid", 0, data_type="BOOLEAN")
            return PolicyAnswer(question, answerable=False)

        ids = {f"c{i + 1}": h.chunk for i, h in enumerate(hits)}
        context = "\n\n".join(f"[{cid}] ({c.citation})\n{c.text}" for cid, c in ids.items())
        data = self.llm.complete_json(
            name="policy-answer-llm",
            system=prompts.ANSWER_SYSTEM,
            user=prompts.ANSWER_USER.format(question=question, context=context),
            model=self.settings.answer_model,
        )

        text = str(data.get("answer") or "").strip()
        if data.get("answerable") is not True or not text:
            log.info("tool=rag.answer refused (not in KB): %r", question)
            observability.score_span("rag_answerable", 0, data_type="BOOLEAN", comment="model refused")
            observability.score_span("rag_citation_valid", 0, data_type="BOOLEAN")
            return PolicyAnswer(question, answerable=False)

        cited = [ids[s] for s in data.get("source_ids", []) if isinstance(s, str) and s in ids]
        citation_valid = bool(cited)
        if not cited:  
            log.warning("rag answer had no valid source_ids; falling back to top hit")
            cited = [hits[0].chunk]
        citations = list(dict.fromkeys(c.citation for c in cited))
        observability.score_span("rag_answerable", 1, data_type="BOOLEAN")
        observability.score_span("rag_citation_valid", 1 if citation_valid else 0, data_type="BOOLEAN")
        log.info("tool=rag.answer answered citations=%s", citations)
        return PolicyAnswer(question, True, text, citations)
