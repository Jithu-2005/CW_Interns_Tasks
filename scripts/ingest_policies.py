"""Run policy-only RAG ingestion into the local persistent Chroma collection."""

from __future__ import annotations

import json

from app.rag.ingestion import ingest_policies


def main() -> None:
    print(json.dumps(ingest_policies(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
