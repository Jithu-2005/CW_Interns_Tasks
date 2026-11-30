"""Heading-aware markdown chunking.

Why not fixed-size windows? Policy documents are structured: a rule and its heading belong together
("4.2 Sick Leave"), and FAQ entries are self-contained answers. So we:
  * split on ## / ### headings and keep the heading path as metadata (used for citations),
  * start a new chunk at every FAQ question ("**Q..."),
  * pack small paragraphs together up to MAX_CHARS, keeping tables intact.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

MAX_CHARS = 900


@dataclass(frozen=True)
class Chunk:
    """A heading-scoped piece of one policy document, with citation metadata."""

    chunk_id: str      
    source: str        
    doc_id: str        
    doc_title: str
    heading: str       
    text: str

    @property
    def citation(self) -> str:
        """Human-readable source reference shown under an answer."""
        short = " > ".join(self.heading.split(" > ")[-2:]) if self.heading else self.doc_title
        return f"{self.source} ({self.doc_id}) - {short}"


def _clean_heading(line: str) -> str:
    """Remove '#', '*' and backticks from a markdown heading line."""
    return re.sub(r"[*`]", "", line.lstrip("#")).strip()


def chunk_markdown(source: str, markdown: str) -> list[Chunk]:
    """Split one policy document into heading-scoped chunks with citation metadata.

    Args:
        source: File name used in citations, e.g. "leave_policy.md".
        markdown: Raw document text.

    Returns:
        Chunks in document order, ids "<stem>#<n>".
    """
    title_m = re.search(r"^#\s+(.+)$", markdown, re.MULTILINE)
    doc_m = re.search(r"\*\*Document ID:\*\*\s*([A-Za-z0-9-]+)", markdown)
    title = title_m.group(1).strip() if title_m else source
    doc_id = doc_m.group(1) if doc_m else source

    sections: list[tuple[str, list[str]]] = []  
    path: list[str] = [] 
    current: list[str] = []
    heading = "Overview"

    def flush():
        """Store the section collected so far, if it has any text."""
        if any(l.strip() for l in current):
            sections.append((heading, list(current)))

    for line in markdown.splitlines():
        m = re.match(r"^(#{1,3})\s+(.*)", line)
        if m and len(m.group(1)) >= 2:
            flush()
            current = []
            level = len(m.group(1))
            path = path[: level - 2] + [_clean_heading(line)]
            heading = " > ".join(path)
        elif m and len(m.group(1)) == 1:
            continue  
        elif line.strip() == "---":
            continue
        else:
            current.append(line)
    flush()

    stem = Path(source).stem
    chunks: list[Chunk] = []
    for heading, lines in sections:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", "\n".join(lines)) if p.strip()]
        buf = ""
        blocks: list[str] = []
        for p in paragraphs:
            starts_new = p.startswith("**Q") or (buf and len(buf) + len(p) > MAX_CHARS)
            if starts_new and buf:
                blocks.append(buf)
                buf = ""
            buf = f"{buf}\n\n{p}" if buf else p
        if buf:
            blocks.append(buf)
        for block in blocks:
            chunks.append(Chunk(f"{stem}#{len(chunks)}", source, doc_id, title, heading, block))
    return chunks


def load_policy_chunks(policies_dir: Path) -> list[Chunk]:
    """Chunk every *.md policy in `policies_dir`.

    Raises:
        FileNotFoundError: If the folder has no policy files (fail fast at start-up, not mid-chat).
    """
    chunks: list[Chunk] = []
    for path in sorted(Path(policies_dir).glob("*.md")):
        chunks.extend(chunk_markdown(path.name, path.read_text(encoding="utf-8")))
    if not chunks:
        raise FileNotFoundError(f"No policy markdown files found in {policies_dir}")
    return chunks
