"""Central configuration. Every tunable lives here and is read from the environment (.env)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  
    pass

ROOT_DIR = Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool) -> bool:
    """Read a boolean environment variable ('1', 'true', 'yes', 'on' are True)."""
    raw = os.getenv(name)
    return default if raw is None else raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_path(name: str, default: Path) -> Path:
    """Read a path environment variable; relative paths are resolved against the project root."""
    raw = os.getenv(name)
    path = Path(raw) if raw else default
    return path if path.is_absolute() else ROOT_DIR / path


@dataclass(frozen=True)
class Settings:
    """Immutable application settings with safe defaults."""

    groq_api_key: str = field(default="", repr=False)  
    groq_base_url: str = "https://api.groq.com/openai/v1"
    planner_model: str = "openai/gpt-oss-120b"
    answer_model: str = "openai/gpt-oss-120b"
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 2
    data_dir: Path = ROOT_DIR / "data"
    database_url: str = field(default="postgresql://hr:hr@localhost:5432/hr_assistant", repr=False)
    db_schema: str = "public"
    db_pool_max: int = 10
    db_connect_timeout_s: float = 10.0
    db_statement_timeout_ms: int = 10_000
    timezone: str = "Asia/Kolkata"
    retriever_backend: str = "chroma"
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"
    chroma_dir: Path = ROOT_DIR / ".chroma"
    chroma_collection: str = "hr_policies"
    retrieval_top_k: int = 4
    retrieval_min_score: float = 2.5
    chroma_min_score: float = 0.50
    history_window: int = 6
    max_message_chars: int = 2000
    enforce_casual_cap: bool = True  
    casual_cap_days: int = 3
    log_level: str = "INFO"

    @property
    def policies_dir(self) -> Path:
        """Folder holding the policy markdown files."""
        return self.data_dir / "policies"

    @property
    def employees_file(self) -> Path:
        """Path of employees.json."""
        return self.data_dir / "employees.json"

    @classmethod
    def from_env(cls) -> "Settings":
        """Build Settings from environment variables (.env is loaded at import). Unset values keep defaults."""
        return cls(
            groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
            groq_base_url=os.getenv("GROQ_BASE_URL", cls.groq_base_url),
            planner_model=os.getenv("GROQ_PLANNER_MODEL", cls.planner_model).strip().removeprefix("groq:") or cls.planner_model,
            answer_model=os.getenv("GROQ_ANSWER_MODEL", cls.answer_model).strip().removeprefix("groq:") or cls.answer_model,
            llm_timeout_s=float(os.getenv("LLM_TIMEOUT_SECONDS", cls.llm_timeout_s)),
            llm_max_retries=int(os.getenv("LLM_MAX_RETRIES", cls.llm_max_retries)),
            data_dir=_env_path("DATA_DIR", cls.data_dir),
            database_url=os.getenv("DATABASE_URL", "").strip() or cls().database_url,
            db_schema=os.getenv("DATABASE_SCHEMA", cls.db_schema),
            db_pool_max=int(os.getenv("DB_POOL_MAX", cls.db_pool_max)),
            db_connect_timeout_s=float(os.getenv("DB_CONNECT_TIMEOUT_SECONDS", cls.db_connect_timeout_s)),
            db_statement_timeout_ms=int(os.getenv("DB_STATEMENT_TIMEOUT_MS", cls.db_statement_timeout_ms)),
            timezone=os.getenv("APP_TIMEZONE", cls.timezone),
            retriever_backend=os.getenv("RETRIEVER_BACKEND", cls.retriever_backend).strip().lower() or cls.retriever_backend,
            embedding_model=os.getenv("EMBEDDING_MODEL", cls.embedding_model).strip() or cls.embedding_model,
            chroma_dir=_env_path("CHROMA_DIR", cls.chroma_dir),
            chroma_collection=os.getenv("CHROMA_COLLECTION", cls.chroma_collection).strip() or cls.chroma_collection,
            retrieval_top_k=int(os.getenv("RETRIEVAL_TOP_K", cls.retrieval_top_k)),
            retrieval_min_score=float(os.getenv("RETRIEVAL_MIN_SCORE", cls.retrieval_min_score)),
            chroma_min_score=float(os.getenv("CHROMA_MIN_SCORE", cls.chroma_min_score)),
            enforce_casual_cap=_env_bool("ENFORCE_CASUAL_CAP", cls.enforce_casual_cap),
            log_level=os.getenv("LOG_LEVEL", cls.log_level).upper(),
        )
