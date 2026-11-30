"""One-line logging setup. Routing decisions, tool calls and errors are logged by name:
   agent.orchestrator / agent.planner / domain.leave_service / rag.answerer / llm.client"""
from __future__ import annotations

import logging


def setup_logging(level: str = "INFO") -> None:
    """Configure root logging once (format: time level logger | message). Safe to call repeatedly."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)  
    logging.getLogger("openai").setLevel(logging.WARNING)
