"""Typed records shared by policy ingestion and retrieval."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PolicyDocument:
    source_file: str
    document_id: str | None
    document_title: str
    document_version: str | None
    effective_date: str | None
    owner: str | None
    content_hash: str
    markdown: str


@dataclass(frozen=True, slots=True)
class PolicyChunk:
    chunk_id: str
    text: str
    source_file: str
    document_id: str | None
    document_title: str
    document_version: str | None
    effective_date: str | None
    section_path: str
    section_heading: str
    content_hash: str
    chunk_index: int

    def chroma_metadata(self) -> dict[str, str | int]:
        return {
            "chunk_id": self.chunk_id,
            "source_file": self.source_file,
            "document_id": self.document_id or "unknown",
            "document_title": self.document_title,
            "document_version": self.document_version or "unknown",
            "effective_date": self.effective_date or "unknown",
            "section_path": self.section_path or "Document",
            "section_heading": self.section_heading or "Document",
            "content_hash": self.content_hash,
            "chunk_index": self.chunk_index,
        }


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    metadata: dict[str, str | int]
    dense_rank: int | None = None
    sparse_rank: int | None = None
    fused_score: float = 0.0
    source_label: str | None = None
    dense_distance: float | None = None


@dataclass(frozen=True, slots=True)
class EvidenceBundle:
    query: str
    chunks: tuple[RetrievedChunk, ...]


@dataclass(frozen=True, slots=True)
class EvidenceSufficiency:
    sufficient: bool
    reason: str
    usable_chunk_count: int
    conflicting: bool = False


@dataclass(frozen=True, slots=True)
class PolicyCitation:
    label: str
    document_title: str
    document_id: str
    section_path: str
    source_file: str
    chunk_id: str


@dataclass(frozen=True, slots=True)
class GroundedAnswer:
    status: str
    answer_text: str
    citations: tuple[PolicyCitation, ...]
    evidence_reason: str
