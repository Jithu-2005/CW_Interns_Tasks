'''Central configuration. Values come from environment variables / .env.'''

from __future__ import annotations
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from dotenv import load_dotenv
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / '.env')

def _path(value: str) -> Path:
    p = Path(value)
    if p.is_absolute():
        return p
    return BASE_DIR / p

@dataclass(frozen=True)
class Settings:
    groq_api_key: 'str'
    groq_model: 'str'
    llm_timeout: 'float'
    llm_max_retries: 'int'
    data_dir: 'Path'
    database_url: 'str'
    log_level: 'str'
    log_file: 'Path | None'
    rag_top_k: 'int'
    rag_min_score: 'float'
    today_override: 'date | None'
    summary_every_messages: 'int'
    chroma_persist_directory: 'Path'
    chroma_collection_name: 'str'
    embedding_model: 'str'
    rrf_k: 'int'
    @property
    def policies_dir(self) -> Path:
        return self.data_dir / 'policies'

    @property
    def employees_file(self) -> Path:
        return self.data_dir / 'employees.json'


def get_settings() -> Settings:
    today_raw = os.getenv('TODAY_OVERRIDE', '').strip()
    log_file = os.getenv('LOG_FILE', 'logs/app.log').strip()
    return Settings(groq_api_key=os.getenv('GROQ_API_KEY', '').strip(), groq_model=os.getenv('GROQ_MODEL', 'openai/gpt-oss-120b').strip(), llm_timeout=float(os.getenv('LLM_TIMEOUT_SECONDS', '30')), llm_max_retries=int(os.getenv('LLM_MAX_RETRIES', '2')), data_dir=_path(os.getenv('DATA_DIR', 'data')), database_url=os.getenv('DATABASE_URL', 'postgresql+psycopg://postgres:postgres@localhost:5432/hr_leave_assistant').strip(), log_level=os.getenv('LOG_LEVEL', 'INFO').upper(), log_file=_path(log_file) if log_file else None, rag_top_k=int(os.getenv('RAG_TOP_K', '4')), rag_min_score=float(os.getenv('RAG_MIN_SCORE', '1.0')), today_override=date.fromisoformat(today_raw) if today_raw else None, summary_every_messages=max(2, int(os.getenv('SUMMARY_EVERY_MESSAGES', '10'))), chroma_persist_directory=_path(os.getenv('CHROMA_PERSIST_DIRECTORY', 'data/chroma_db')), chroma_collection_name=os.getenv('CHROMA_COLLECTION_NAME', 'hr_policy_chunks').strip(), embedding_model=os.getenv('EMBEDDING_MODEL', 'BAAI/bge-small-en-v1.5').strip(), rrf_k=int(os.getenv('RRF_K', '60')))

