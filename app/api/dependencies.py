"""FastAPI dependency providers."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol

from fastapi import HTTPException, Request, status
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.database.connection import Database
from app.llm.client import LLMClientProtocol
from app.rag.answer_generator import (
    UNAVAILABLE_TEXT,
    assess_evidence,
    generate_grounded_answer,
)
from app.rag.embeddings import BgeEmbeddingService
from app.rag.hybrid_retriever import HybridPolicyRetriever
from app.rag.schemas import EvidenceBundle
from app.rag.vector_store import ChromaPolicyStore
from app.rag.citation_validator import build_grounded_prompt
from app.llm.openrouter import OpenRouterClient
from app.llm.tracing import TracingLLMClient
from app.observability import LangfuseClient, observation


class RAGAnswerProtocol(Protocol):
    def answer(self, message: str) -> dict[str, object]: ...


class DependencyServices:
    def __init__(self, database: Database | None = None) -> None:
        self.database = database


async def get_database(request: Request) -> Database | None:
    return getattr(request.app.state, "database", None)


async def get_db_session(request: Request) -> AsyncIterator[AsyncSession]:
    database = getattr(request.app.state, "database", None)
    if database is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="PostgreSQL is unavailable.",
        )
    async with database.session() as session:
        yield session


class RAGService:
    """Orchestrate policy retrieval, generation, and grounding validation."""

    def __init__(
        self,
        llm: LLMClientProtocol | None = None,
        langfuse: LangfuseClient | None = None,
    ) -> None:
        self.store = ChromaPolicyStore()
        self.embedder = BgeEmbeddingService(batch_size=8)
        self.retriever = HybridPolicyRetriever(
            self.store,
            self.embedder,
            dense_k=5,
            sparse_k=5,
            result_k=5,
        )
        self.llm = llm
        self.langfuse = langfuse

    def answer(
        self,
        message: str,
        *,
        on_token: Any | None = None,
    ) -> dict[str, object]:
        result, _ = self.answer_with_evidence(message, on_token=on_token)
        return result

    def answer_with_evidence(
        self,
        message: str,
        *,
        on_token: Any | None = None,
    ) -> tuple[dict[str, object], EvidenceBundle]:
        with observation(
            self.langfuse,
            name="rag.answer",
            as_type="chain",
        ):
            with observation(
                self.langfuse,
                name="rag.retrieve",
                as_type="retriever",
            ):
                evidence = self.retriever.retrieve(message)
            return self._answer_evidence(evidence, on_token=on_token), evidence

    def _answer_evidence(
        self,
        evidence: EvidenceBundle,
        *,
        on_token: Any | None = None,
    ) -> dict[str, object]:
        with observation(
            self.langfuse,
            name="rag.assess_evidence",
            metadata={"retrieved_chunk_count": len(evidence.chunks)},
        ):
            assessment = assess_evidence(evidence)
        if not assessment.sufficient:
            return {
                "status": "unavailable",
                "assistant_message": UNAVAILABLE_TEXT,
                "citations": [],
                "evidence_reason": assessment.reason,
            }
        if self.llm is not None:
            try:
                system_prompt = (
                    "Return a concise policy answer using only the numbered evidence "
                    "supplied in the user prompt. Put [S1], [S2], or another exact "
                    "retrieved source label immediately after each factual claim. "
                    "Do not add dates, eligibility, amounts, names, or rules absent "
                    "from the evidence. Do not add uncited claims or invented source "
                    "labels. If the evidence does not support the question, return "
                    "the exact sentence: This information is unavailable in the "
                    "supplied policy knowledge base."
                )
                user_prompt = build_grounded_prompt(evidence)
                if on_token is not None and hasattr(self.llm, "stream_text"):
                    chunks: list[str] = []
                    for token in self.llm.stream_text(
                        system=system_prompt,
                        prompt=user_prompt,
                    ):
                        chunks.append(token)
                        on_token(token)
                    draft = "".join(chunks)
                else:
                    draft = self.llm.complete_text(
                        system=system_prompt,
                        prompt=user_prompt,
                    ).text
                with observation(
                    self.langfuse,
                    name="rag.validate_answer",
                    metadata={"citation_validation": "deterministic"},
                ):
                    answer = generate_grounded_answer(evidence, draft_answer=draft)
                if answer.status == "answered":
                    citations = [
                        {
                            "label": citation.label,
                            "document_title": citation.document_title,
                            "document_id": citation.document_id,
                            "section_path": citation.section_path,
                            "source_file": citation.source_file,
                            "chunk_id": citation.chunk_id,
                        }
                        for citation in answer.citations
                    ]
                    return {
                        "status": "completed",
                        "assistant_message": answer.answer_text,
                        "citations": citations,
                        "evidence_reason": answer.evidence_reason,
                    }
                return {
                    "status": "unavailable",
                    "assistant_message": answer.answer_text,
                    "citations": [],
                    "evidence_reason": answer.evidence_reason,
                }
            except Exception:
                return {
                    "status": "generation_unavailable",
                    "assistant_message": (
                        "Policy evidence was retrieved, but answer generation is temporarily unavailable."
                    ),
                    "citations": [],
                    "evidence_reason": "LLM provider failure.",
                }
        return {
            "status": "generation_unavailable",
            "assistant_message": (
                "Policy evidence was retrieved, but answer generation is unavailable "
                "because no LLM provider is configured."
            ),
            "citations": [],
            "evidence_reason": "Evidence exists, but generation is unavailable.",
        }


def create_rag_service(
    settings: Settings | None = None,
    langfuse: LangfuseClient | None = None,
) -> RAGService:
    settings = settings or get_settings()
    llm = None
    api_key = settings.openrouter_api_key or settings.llm_api_key
    if (
        settings.llm_provider == "openrouter"
        and api_key is not None
        and settings.llm_model
    ):
        llm = OpenRouterClient(
            api_key=api_key,
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
        if langfuse is not None:
            llm = TracingLLMClient(llm, langfuse)
    return RAGService(llm=llm, langfuse=langfuse)


async def get_rag_service(request: Request) -> RAGAnswerProtocol:
    service = getattr(request.app.state, "rag_service", None)
    if service is None:
        service = create_rag_service(
            langfuse=getattr(request.app.state, "langfuse", None),
        )
        request.app.state.rag_service = service
    return service


async def check_database_ready(database: Database | None) -> bool:
    if database is None:
        return False
    async with database.session() as session:
        await session.execute(text("SELECT 1"))
    return True
