'''Wires all components together (one place, easy to swap the LLM in tests).'''

from __future__ import annotations
import logging
from datetime import date
from typing import Callable
from app.agent.orchestrator import Assistant
from app.agent.router import IntentRouter
from app.config import Settings
from app.leave.repository import (Database, LeaveRepository, SessionStore)
from app.leave.service import EmployeeDirectory, LeaveService
from app.llm.base import LLMClient, UnavailableLLM
from app.rag.chunker import load_policy_chunks
from app.rag.qa import PolicyQA
from app.rag.retriever import BM25Retriever, HybridRetriever
from app.rag.vector_store import PolicyVectorStore
log = logging.getLogger(__name__)

def build_llm(settings: Settings) -> LLMClient:
    if not settings.groq_api_key:
        log.warning('GROQ_API_KEY is not set - the assistant will start but model calls will fail gracefully')
        return UnavailableLLM()
    from app.llm.groq_client import GroqLLM
    log.info('Using Groq model %s', settings.groq_model)
    return GroqLLM(settings.groq_api_key, settings.groq_model, settings.llm_timeout, settings.llm_max_retries)

def build_assistant(settings: Settings, llm: LLMClient | None=None, clock: Callable[[], date] | None=None) -> Assistant:
    llm = llm or build_llm(settings)
    if clock is None:
        today = settings.today_override
        clock = (lambda: today) if today else date.today
    chunks = load_policy_chunks(settings.policies_dir)
    log.info('Loaded %d policy chunks from %s', len(chunks), settings.policies_dir)
    db = Database(settings.database_url)
    db.initialize()
    repo = LeaveRepository(db)
    store = SessionStore(db)
    directory = EmployeeDirectory(settings.employees_file)
    leave = LeaveService(directory, repo, clock)
    vector_store = PolicyVectorStore(persist_directory=settings.chroma_persist_directory, collection_name=settings.chroma_collection_name, embedding_model=settings.embedding_model)
    vector_store.sync_policy_chunks(chunks)
    bm25 = BM25Retriever(chunks)
    hybrid_retriever = HybridRetriever(bm25_retriever=bm25, vector_store=vector_store, rrf_k=settings.rrf_k)
    qa = PolicyQA(retriever=hybrid_retriever, llm=llm, top_k=settings.rag_top_k)
    router = IntentRouter(llm)
    assistant = Assistant(router=router, qa=qa, leave=leave, store=store, summary_every_messages=settings.summary_every_messages)
    log.info('HR Assistant initialized successfully')
    return assistant

