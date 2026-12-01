"""Repeatable policy ingestion with source-hash based change detection."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Protocol

from app.rag.chunking import chunk_document
from app.rag.document_loader import load_policy_documents
from app.rag.schemas import PolicyChunk
from app.rag.vector_store import ChromaPolicyStore


class DocumentEmbedder(Protocol):
    def count_tokens(self, text: str) -> int: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


def ingest_policies(
    *,
    project_root: Path | None = None,
    store: ChromaPolicyStore | None = None,
    embedder: DocumentEmbedder | None = None,
) -> dict[str, int]:
    root = project_root or Path.cwd()
    if store is None:
        store = ChromaPolicyStore(root / "data" / "rag" / "chroma")
    if embedder is None:
        from app.rag.embeddings import BgeEmbeddingService

        embedder = BgeEmbeddingService()
    manifest_path = root / "data" / "rag" / "ingestion_manifest.json"
    manifest = _read_manifest(manifest_path)
    summary = {"documents": 0, "unchanged": 0, "chunks_upserted": 0, "chunks_removed": 0}

    for document in load_policy_documents(root):
        summary["documents"] += 1
        previous = manifest.get("documents", {}).get(document.source_file, {})
        old_ids = previous.get("chunk_ids", [])
        if previous.get("content_hash") == document.content_hash and set(old_ids).issubset(store.existing_ids(old_ids)):
            summary["unchanged"] += 1
            continue

        chunks = chunk_document(document, embedder.count_tokens)
        vectors = embedder.embed_documents([chunk.text for chunk in chunks])
        store.upsert(chunks, vectors)
        new_ids = [chunk.chunk_id for chunk in chunks]
        stale = sorted(set(old_ids) - set(new_ids))
        store.delete_ids(stale)
        manifest.setdefault("documents", {})[document.source_file] = {
            "content_hash": document.content_hash,
            "document_id": document.document_id,
            "document_version": document.document_version,
            "effective_date": document.effective_date,
            "chunk_ids": new_ids,
        }
        _write_manifest(manifest_path, manifest)
        summary["chunks_upserted"] += len(chunks)
        summary["chunks_removed"] += len(stale)
    return summary


def _read_manifest(path: Path) -> dict[str, object]:
    if not path.exists():
        return {"documents": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("documents"), dict):
        raise ValueError("Policy ingestion manifest has an invalid format")
    return data


def _write_manifest(path: Path, data: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="policy-manifest-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as file:
            json.dump(data, file, indent=2, sort_keys=True)
            file.write("\n")
        Path(temporary).replace(path)
    finally:
        Path(temporary).unlink(missing_ok=True)
