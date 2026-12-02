'''Split the markdown policy files into small, citable chunks (by heading / FAQ item).'''

from __future__ import annotations
import re
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Chunk:
    chunk_id: 'str'
    source_file: 'str'
    doc_id: 'str'
    doc_title: 'str'
    section: 'str'
    text: 'str'
    @property
    def citation(self) -> str:
        return f'{self.source_file} ({self.doc_id}) - {self.section}'

    @property
    def index_text(self) -> str:
        return f'{self.doc_title} {self.section} {self.section}\n{self.text}'


_H1 = re.compile('^#\\s+(.*)')
_H2 = re.compile('^##\\s+(.*)')
_H3 = re.compile('^###\\s+(.*)')
_DOC_ID = re.compile('\\*\\*Document ID:\\*\\*\\s*([A-Z0-9\\-]+)')
_FAQ_Q = re.compile('^\\*\\*(Q\\d+[:.].*?)\\*\\*')

def _clean(lines: list[str]) -> str:
    text = '\n'.join(lines).strip()
    return re.sub('\\n---+\\s*$', '', text).strip()

def chunk_markdown(path: Path) -> list[Chunk]:
    raw = path.read_text(encoding='utf-8')
    lines = raw.splitlines()
    title = next((m.group(1).strip() for l in lines if (m := _H1.match(l))), path.stem)
    m_id = _DOC_ID.search(raw)
    doc_id = m_id.group(1) if m_id else path.stem
    blocks = []
    h2, h3, buf = 'Overview', '', []
    def flush() -> None:
        if _clean(buf):
            blocks.append((h2, h3, list(buf)))

    for line in lines:
        if not _H1.match(line) or line.startswith('##'):
            if (m := _H2.match(line)):
                flush()
                h2, h3, buf = m.group(1).strip(), '', []
            elif (m := _H3.match(line)):
                flush()
                h3, buf = m.group(1).strip(), []
            else:
                buf.append(line)
    flush()
    chunks = []
    def add(section: str, body: str) -> None:
        if body.strip():
            chunks.append(Chunk(f'{path.stem}:{len(chunks) + 1}', path.name, doc_id, title, section, body.strip()))

    for h2_title, h3_title, blines in blocks:
        if 'frequently asked' in h2_title.lower():
            current_q, current = '', []
            for line in blines + ['**Q0: __end__**']:
                qm = _FAQ_Q.match(line.strip())
                if qm:
                    if current_q and _clean(current):
                        add(f'FAQ - {current_q}', _clean(current))
                    current_q, current = qm.group(1), [line]
                else:
                    current.append(line)
            continue
        section = f'{h2_title} > {h3_title}' if h3_title else h2_title
        add(section, _clean(blines))
    return chunks

def load_policy_chunks(policies_dir: Path) -> list[Chunk]:
    files = sorted(policies_dir.glob('*.md'))
    if not files:
        raise FileNotFoundError(f'No policy .md files found in {policies_dir}')
    out = []
    for f in files:
        out.extend(chunk_markdown(f))
    return out

