"""Heading and Markdown block aware policy chunking."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from app.rag.metadata import make_chunk
from app.rag.schemas import PolicyChunk, PolicyDocument

TokenCounter = Callable[[str], int]
_FAQ = re.compile(r"^\*\*Q\d+:", re.IGNORECASE)
_TABLE_SEPARATOR = re.compile(r"^\|?\s*:?-{3,}.*-?:?\s*\|\s*$")


@dataclass(frozen=True, slots=True)
class _Block:
    text: str
    kind: str
    section_path: str


def approximate_token_count(text: str) -> int:
    """Conservative fallback for callers without the model tokenizer."""
    return max(1, len(re.findall(r"\w+|[^\w\s]", text)))


def chunk_document(
    document: PolicyDocument,
    token_counter: TokenCounter = approximate_token_count,
    *,
    target_tokens: int = 360,
    max_tokens: int = 450,
    overlap_tokens: int = 40,
) -> list[PolicyChunk]:
    if not 0 < target_tokens <= max_tokens:
        raise ValueError("target_tokens must be positive and no greater than max_tokens")
    blocks = _parse_blocks(document.markdown)
    chunks: list[PolicyChunk] = []
    pending: list[_Block] = []

    def flush() -> None:
        nonlocal pending
        if not pending:
            return
        text = _render(pending[0].section_path, "\n\n".join(b.text for b in pending))
        chunks.append(make_chunk(document, text, pending[0].section_path, len(chunks)))
        pending = []

    for block in blocks:
        rendered = _render(block.section_path, block.text)
        count = token_counter(rendered)
        if block.kind == "table":
            flush()
            chunks.extend(
                _split_table(document, block, token_counter, max_tokens, len(chunks))
                if count > max_tokens
                else [make_chunk(document, rendered, block.section_path, len(chunks))]
            )
            continue
        if block.kind == "faq":
            flush()
            if count <= max_tokens:
                chunks.append(make_chunk(document, rendered, block.section_path, len(chunks)))
            else:
                pieces = _split_long_block(block, token_counter, max_tokens, overlap_tokens)
                for piece in pieces:
                    text = _render(block.section_path, piece)
                    if token_counter(text) > max_tokens:
                        raise ValueError("FAQ fragment exceeds the configured token maximum")
                    chunks.append(make_chunk(document, text, block.section_path, len(chunks)))
            continue
        if count > max_tokens:
            flush()
            pieces = _split_long_block(block, token_counter, max_tokens, overlap_tokens)
            for piece in pieces:
                chunks.append(make_chunk(document, _render(block.section_path, piece), block.section_path, len(chunks)))
            continue
        if pending and (
            pending[-1].section_path != block.section_path
            or token_counter(_render(block.section_path, "\n\n".join(b.text for b in pending + [block]))) > target_tokens
        ):
            flush()
        pending.append(block)
    flush()
    if any(token_counter(chunk.text) > max_tokens for chunk in chunks):
        raise ValueError("Chunk exceeded the configured token maximum")
    return chunks


def _parse_blocks(markdown: str) -> list[_Block]:
    lines = markdown.splitlines()
    headings: list[str] = []
    result: list[_Block] = []
    i = 0
    content_started = False
    while i < len(lines):
        line = lines[i].rstrip()
        heading = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if heading:
            level, title = len(heading.group(1)), heading.group(2).strip()
            if level <= 3:
                headings = headings[: level - 1] + [title]
                if level == 2:
                    headings = [title]
                content_started = content_started or level >= 2
            i += 1
            continue
        if not content_started or not line.strip() or line.strip() == "---":
            i += 1
            continue
        section = " > ".join(headings[1:] if headings and headings[0].startswith("# ") else headings)
        # H1 is the document title; the parser stores H2 as the first path member.
        if headings and not headings[0].startswith("# ") and len(headings) > 1:
            section = " > ".join(headings)
        if not section:
            section = "Document"
        if _FAQ.match(line):
            body = [line]
            i += 1
            while i < len(lines):
                next_line = lines[i].rstrip()
                if re.match(r"^#{1,3}\s+", next_line) or _FAQ.match(next_line):
                    break
                body.append(next_line)
                i += 1
            result.append(_Block("\n".join(body).strip(), "faq", section))
            continue
        if line.lstrip().startswith("|"):
            body = [line]
            i += 1
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                body.append(lines[i].rstrip())
                i += 1
            result.append(_Block("\n".join(body), "table", section))
            continue
        body = [line]
        is_list = bool(re.match(r"^\s*(?:[-*+] |\d+[.)] )", line))
        i += 1
        while i < len(lines):
            next_line = lines[i].rstrip()
            if not next_line.strip() or re.match(r"^#{1,3}\s+", next_line) or _FAQ.match(next_line) or next_line.lstrip().startswith("|"):
                break
            if is_list and not re.match(r"^\s*(?:[-*+] |\d+[.)] |  )", next_line):
                break
            body.append(next_line)
            i += 1
        result.append(_Block("\n".join(body).strip(), "list" if is_list else "paragraph", section))
    return result


def _render(section: str, body: str) -> str:
    return f"{section}\n\n{body}" if section and section != "Document" else body


def _split_long_block(block: _Block, count: TokenCounter, maximum: int, overlap: int) -> list[str]:
    heading_tokens = count(_render(block.section_path, "")) if block.section_path else 0
    body_maximum = max(1, maximum - heading_tokens - min(8, maximum // 10))
    if block.kind == "faq":
        match = re.match(r"^(\*\*Q\d+:.*?\*\*)\s*(.*)$", block.text, flags=re.DOTALL)
        if match:
            question, answer = match.groups()
            prefix = f"{question}\n"
            answer_pieces = _recursive_text_split(answer, count, max(1, body_maximum - count(prefix)), overlap)
            return [prefix + piece for piece in answer_pieces]
    return _recursive_text_split(block.text, count, body_maximum, overlap)


def _recursive_text_split(text: str, count: TokenCounter, maximum: int, overlap: int) -> list[str]:
    units = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    units = [piece for unit in units if unit for piece in _fit_unit(unit, count, maximum)]
    result: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current} {unit}".strip()
        if current and count(candidate) > maximum:
            result.append(current)
            tail = _tail_by_tokens(current, count, overlap)
            overlapped = f"{tail} {unit}".strip()
            current = overlapped if count(overlapped) <= maximum else unit
        else:
            current = candidate
    if current:
        result.append(current)
    if not result:
        return _character_split(text, count, maximum)
    return result


def _fit_unit(unit: str, count: TokenCounter, maximum: int) -> list[str]:
    if count(unit) <= maximum:
        return [unit]
    words = unit.split()
    if len(words) > 1:
        pieces: list[str] = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if current and count(candidate) > maximum:
                pieces.append(current)
                current = word
            else:
                current = candidate
        if current:
            pieces.append(current)
        fitted: list[str] = []
        for piece in pieces:
            fitted.extend(_character_split(piece, count, maximum) if count(piece) > maximum else [piece])
        return fitted
    return _character_split(unit, count, maximum)


def _tail_by_tokens(text: str, count: TokenCounter, limit: int) -> str:
    words = text.split()
    tail: list[str] = []
    for word in reversed(words):
        candidate = " ".join([word, *reversed(tail)])
        if count(candidate) > limit:
            break
        tail.insert(0, word)
    return " ".join(tail)


def _character_split(text: str, count: TokenCounter, maximum: int) -> list[str]:
    pieces: list[str] = []
    start, end = 0, max(1, len(text))
    while start < len(text):
        low, high = start + 1, len(text)
        best = low
        while low <= high:
            mid = (low + high) // 2
            if count(text[start:mid]) <= maximum:
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        pieces.append(text[start:best])
        start = best
    return pieces


def _split_table(
    document: PolicyDocument,
    block: _Block,
    count: TokenCounter,
    maximum: int,
    first_index: int,
) -> list[PolicyChunk]:
    rows = block.text.splitlines()
    if len(rows) < 2 or not _TABLE_SEPARATOR.match(rows[1]):
        return [make_chunk(document, _render(block.section_path, block.text), block.section_path, first_index)]
    header, separator, *data_rows = rows
    chunks: list[PolicyChunk] = []
    current = [header, separator]
    for row in data_rows:
        candidate = current + [row]
        if len(current) > 2 and count(_render(block.section_path, "\n".join(candidate))) > maximum:
            chunks.append(make_chunk(document, _render(block.section_path, "\n".join(current)), block.section_path, first_index + len(chunks)))
            current = [header, separator, row]
        else:
            current = candidate
    if len(current) > 2:
        chunks.append(make_chunk(document, _render(block.section_path, "\n".join(current)), block.section_path, first_index + len(chunks)))
    if not chunks:
        chunks.append(make_chunk(document, _render(block.section_path, block.text), block.section_path, first_index))
    return chunks
