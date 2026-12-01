"""Stable source and chunk metadata construction."""

from __future__ import annotations

import hashlib

from app.rag.schemas import PolicyChunk, PolicyDocument


def make_chunk_id(document: PolicyDocument, section_path: str, text: str) -> str:
    identity = "\0".join(
        (
            document.source_file,
            document.document_id or "unknown",
            document.document_version or "unknown",
            section_path,
            text,
        )
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def make_chunk(
    document: PolicyDocument,
    text: str,
    section_path: str,
    index: int,
) -> PolicyChunk:
    path = section_path or "Document"
    return PolicyChunk(
        chunk_id=make_chunk_id(document, path, text),
        text=text,
        source_file=document.source_file,
        document_id=document.document_id,
        document_title=document.document_title,
        document_version=document.document_version,
        effective_date=document.effective_date,
        section_path=path,
        section_heading=path.split(" > ")[-1],
        content_hash=document.content_hash,
        chunk_index=index,
    )
