import hashlib

from app.rag.chunking import chunk_document
from app.rag.schemas import PolicyDocument


def _document(markdown: str) -> PolicyDocument:
    return PolicyDocument("sample.md", "HR-X-1", "Sample", "1.0", "2026-01-01", None, hashlib.sha256(markdown.encode()).hexdigest(), markdown)


def _words(text: str) -> int:
    return len(text.split())


def test_faq_question_answer_stays_in_own_chunk_and_table_header_is_preserved():
    markdown = """# Sample

**Document ID:** HR-X-1

## FAQ

**Q1: First question?**
First answer.

**Q2: Second question?**
Second answer.

## Table

| Key | Value |
|---|---|
| A | One |
| B | Two |
"""
    chunks = chunk_document(_document(markdown), _words, target_tokens=20, max_tokens=40)

    faq_chunks = [chunk.text for chunk in chunks if "**Q" in chunk.text]
    assert len(faq_chunks) == 2
    assert "First answer." in faq_chunks[0]
    assert "Second answer." in faq_chunks[1]
    table = next(chunk.text for chunk in chunks if "| Key | Value |" in chunk.text)
    assert "|---|---|" in table
    assert "| A | One |" in table and "| B | Two |" in table


def test_long_section_fragments_respect_maximum_and_keep_heading():
    text = " ".join(f"sentence{i}." for i in range(90))
    markdown = f"# Sample\n\n## Long Rule\n\n{text}"
    chunks = chunk_document(_document(markdown), _words, target_tokens=30, max_tokens=40, overlap_tokens=4)

    assert len(chunks) > 1
    assert all(_words(chunk.text) <= 40 for chunk in chunks)
    assert all("Long Rule" in chunk.text for chunk in chunks)
