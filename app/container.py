"""Composition root: builds the object graph once. Used by the API, the CLI and the tests."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Callable, Optional

from app.agent.leave_flow import LeaveFlow
from app.agent.orchestrator import Orchestrator
from app.agent.planner import Planner
from app.config import Settings
from app.domain.employees import EmployeeDirectory
from app.domain.leave_service import LeaveService
from app.llm.client import GroqLLM, LLMClient
from app.rag.answerer import PolicyAnswerer
from app.rag.chunker import load_policy_chunks
from app.rag.retriever import BM25Retriever, ChromaRetriever, Retriever
from app.storage.db import Database
from app.storage.leave_repo import LeaveRepository
from app.storage.session_repo import SessionRepository


@dataclass
class Container:
    """The built object graph. Call `close()` on shutdown to release database connections."""

    settings: Settings
    db: Database
    leave_service: LeaveService
    orchestrator: Orchestrator
    llm: LLMClient
    sessions: SessionRepository

    def close(self) -> None:
        """Release the PostgreSQL connection pool."""
        self.db.close()


def _build_retriever(settings: Settings) -> Retriever:
    """Build the configured policy retriever (ChromaDB + Qwen3 embeddings, or BM25 fallback)."""
    chunks = load_policy_chunks(settings.policies_dir)
    if settings.retriever_backend == "bm25":
        return BM25Retriever(chunks)
    return ChromaRetriever(
        chunks,
        persist_dir=settings.chroma_dir,
        collection_name=settings.chroma_collection,
        model_name=settings.embedding_model,
        min_score=settings.chroma_min_score,
    )


def build_container(settings: Optional[Settings] = None, llm: Optional[LLMClient] = None,
                    today_fn: Optional[Callable[[], date]] = None) -> Container:
    """Build the whole object graph. Called from FastAPI `lifespan`, the CLI and tests (never at import).

    Args:
        settings: Defaults to `Settings.from_env()`.
        llm: Defaults to `GroqLLM`. Tests pass a ScriptedLLM.
        today_fn: Clock override for deterministic tests.

    Raises:
        FileNotFoundError: Missing employees.json or policy files (fail fast at start-up).
        psycopg_pool.PoolTimeout: PostgreSQL is unreachable.
    """
    settings = settings or Settings.from_env()
    llm = llm or GroqLLM(settings)
    # Load files first, so a missing file fails before any database connection is opened.
    employees = EmployeeDirectory(settings.employees_file)
    retriever = _build_retriever(settings)
    db = Database(settings.database_url, schema=settings.db_schema, pool_max=settings.db_pool_max,
                  connect_timeout_s=settings.db_connect_timeout_s,
                  statement_timeout_ms=settings.db_statement_timeout_ms)
    leave_service = LeaveService(db, LeaveRepository(), employees, settings)
    sessions = SessionRepository(db)
    orchestrator = Orchestrator(
        planner=Planner(llm, settings),
        answerer=PolicyAnswerer(retriever, llm, settings),
        leave_service=leave_service,
        flow=LeaveFlow(leave_service, employees),
        employees=employees,
        sessions=sessions,
        settings=settings,
        today_fn=today_fn,
    )
    return Container(settings, db, leave_service, orchestrator, llm, sessions)
