"""Graph construction and PostgreSQL checkpoint lifecycle."""

from __future__ import annotations

import asyncio
import sys
from uuid import UUID

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command
from sqlalchemy import text

from app.graph.classifier import DeterministicIntentClassifier
from app.graph.context import GraphContext
from app.graph.workflow import build_read_only_graph
from app.graph.classifier import OpenRouterIntentClassifier
from app.core.config import get_settings
from app.llm.openrouter import OpenRouterClient
from app.llm.tracing import TracingLLMClient
from app.observability import observation

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


class ConcurrentThreadError(RuntimeError):
    pass


class GraphService:
    def __init__(self, database=None, rag=None, langfuse=None) -> None:
        self.database = database
        self.rag = rag
        self.langfuse = langfuse
        self.classifier = DeterministicIntentClassifier()
        self.checkpointer = None
        self.checkpointer_context = None
        self.graph = None

    async def initialize(self) -> None:
        settings = get_settings()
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
            classifier_llm = (
                TracingLLMClient(llm, self.langfuse)
                if self.langfuse is not None
                else llm
            )
            self.classifier = OpenRouterIntentClassifier(classifier_llm)
        if self.database is not None:
            raw_url = self.database.engine.url.render_as_string(hide_password=False)
            if raw_url.startswith("postgresql+asyncpg://"):
                raw_url = "postgresql://" + raw_url.split("://", 1)[1]
            self.checkpointer_context = AsyncPostgresSaver.from_conn_string(raw_url)
            self.checkpointer = await self.checkpointer_context.__aenter__()
            await self.checkpointer.setup()
        self.graph = build_read_only_graph(self.checkpointer)

    async def close(self) -> None:
        if self.checkpointer_context is not None:
            await self.checkpointer_context.__aexit__(None, None, None)

    async def invoke(
        self,
        *,
        session_id: UUID,
        thread_id: str,
        employee_id: str,
        message: str,
    ) -> dict[str, object]:
        if self.graph is None:
            await self.initialize()
        if self.database is not None:
            async with self.database.session() as lock_session:
                async with lock_session.begin():
                    lock_result = await lock_session.execute(
                        text(
                            "SELECT pg_try_advisory_xact_lock("
                            "hashtext(:thread_id)) AS acquired"
                        ),
                        {"thread_id": thread_id},
                    )
                    acquired = lock_result.scalar_one()
                    if not acquired:
                        raise ConcurrentThreadError(
                            "Another operation is already active for this thread."
                        )
                    return await self._invoke_locked(
                        session_id=session_id,
                        thread_id=thread_id,
                        employee_id=employee_id,
                        message=message,
                    )
        return await self._invoke_locked(
            session_id=session_id,
            thread_id=thread_id,
            employee_id=employee_id,
            message=message,
        )

    async def _invoke_locked(
        self,
        *,
        session_id: UUID,
        thread_id: str,
        employee_id: str,
        message: str,
    ) -> dict[str, object]:
        context = GraphContext(
            employee_id=employee_id,
            session_id=session_id,
            thread_id=thread_id,
            rag=self.rag,
            database=self.database,
            classifier=self.classifier,
        )
        config = {"configurable": {"thread_id": thread_id}}
        state = await self.graph.aget_state(config)
        has_pending_interrupt = any(
            getattr(task, "interrupts", ())
            for task in getattr(state, "tasks", ())
        )
        graph_input = {
                "messages": [],
                "current_user_message": message,
                "current_turn_id": str(UUID(int=0)),
                "intent_results": {},
                "errors": (),
        }
        with observation(
            self.langfuse,
            name="langgraph.invoke",
            as_type="chain",
            metadata={"resuming_confirmation": has_pending_interrupt},
        ):
            if has_pending_interrupt:
                result = await self.graph.ainvoke(
                    Command(
                        resume=message,
                        update={
                            "current_user_message": message,
                            "intent_results": {},
                            "errors": (),
                        },
                    ),
                    context=context,
                    config=config,
                )
            else:
                result = await self.graph.ainvoke(
                    graph_input,
                    context=context,
                    config=config,
                )
        confirmation = result.get("confirmation_state") or {}
        if confirmation.get("status") == "awaiting_confirmation":
            status = "awaiting_user_input"
        elif confirmation.get("status") == "cancelled":
            status = "cancelled"
        elif confirmation.get("status") == "submitted":
            status = "completed"
        else:
            status = "completed"
        if any(
            item.status == "validation_failed"
            for item in result.get("intent_results", {}).values()
        ):
            status = "validation_failed"
        if "final_response" not in result:
            ordered = sorted(
                result.get("intent_results", {}).values(),
                key=lambda item: item.sequence,
            )
            final_response = "\n".join(item.assistant_message for item in ordered)
            if not final_response:
                final_response = "Leave application is awaiting a response."
        else:
            final_response = result["final_response"]
        intent_results = [
            {
                "intent_id": item.intent_id,
                "sequence": item.sequence,
                "status": item.status,
                "assistant_message": item.assistant_message,
                "citations": item.citations,
            }
            for item in sorted(
                result.get("intent_results", {}).values(),
                key=lambda item: item.sequence,
            )
        ]
        citations = [
            citation
            for item in intent_results
            for citation in item["citations"]
        ]
        pending_action = None
        if confirmation.get("status") == "awaiting_confirmation":
            draft = result.get("pending_leave") or {}
            if all(
                draft.get(key) is not None
                for key in ("draft_id", "leave_type", "start_date", "days")
            ):
                pending_action = {
                    "type": "leave_confirmation",
                    "draft_id": str(draft["draft_id"]),
                    "draft_version": int(draft.get("draft_version", 1)),
                    "leave_type": str(draft["leave_type"]),
                    "start_date": str(draft["start_date"]),
                    "days": int(draft["days"]),
                    "status": str(
                        (result.get("validation_result") or {}).get(
                            "status",
                            "VALIDATION_REQUIRED",
                        )
                    ),
                    "allowed_actions": ["confirm", "modify", "cancel"],
                }
        return {
            "status": status,
            "assistant_message": final_response,
            "intent_results": intent_results,
            "citations": citations,
            "pending_action": pending_action,
        }
