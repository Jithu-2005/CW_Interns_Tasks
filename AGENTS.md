# Project instructions

- Follow `ARCHITECTURE.md` and `Task.md`; treat them as the approved design and requirements.
- Implement one milestone at a time. Never start another milestone without explicit approval.
- Use PostgreSQL for business data; never substitute SQLite.
- Use SQLAlchemy for business database access.
- Keep policy documents in the RAG corpus separate from employee records and balances.
- Keep LangGraph orchestration separate from business services.
- Never allow the LLM unrestricted database access or direct authority to perform business writes.
- Enforce leave rules with deterministic Python business logic.
- Require explicit user confirmation before submitting a leave request.
- Write focused tests for new functionality and report the commands and observed results.
- Do not modify the original task or policy documents in `task_data/`.
- Do not commit, push, deploy, or begin a later milestone without explicit approval.
