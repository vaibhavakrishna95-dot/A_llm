"""Markdown heading-aware loader and chunker for campus knowledge documents."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DocumentChunk:
    """A single retrievable text chunk with provenance metadata."""

    chunk_id: str
    source_file: str
    title: str
    section: str
    text: str


_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")


def _split_large_section(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split oversized section text by paragraph boundaries with character overlap."""
    if len(text) <= max_chars:
        return [text]

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= max_chars:
            current = candidate
            continue

        if current:
            chunks.append(current)
            tail = current[-overlap_chars:].strip() if overlap_chars > 0 else ""
            current = f"{tail}\n\n{para}".strip() if tail else para
        else:
            # Single long paragraph: hard slice with overlap.
            start = 0
            step = max(1, max_chars - overlap_chars)
            while start < len(para):
                chunks.append(para[start : start + max_chars].strip())
                start += step
            current = ""

    if current:
        chunks.append(current)

    return chunks


def chunk_markdown(
    content: str,
    source_file: str,
    max_chars: int = 900,
    overlap_chars: int = 120,
) -> list[DocumentChunk]:
    """Split a Markdown document into heading-tagged chunks."""
    lines = content.splitlines()
    doc_title = source_file
    current_section = "General"
    buffer: list[str] = []
    raw_sections: list[tuple[str, str]] = []

    for line in lines:
        match = _HEADING_RE.match(line)
        if match:
            level, heading_text = len(match.group(1)), match.group(2)
            if buffer:
                body = "\n".join(buffer).strip()
                if body:
                    raw_sections.append((current_section, body))
                buffer = []
            if level == 1:
                doc_title = heading_text
                current_section = heading_text
            else:
                current_section = heading_text
        else:
            buffer.append(line)

    if buffer:
        body = "\n".join(buffer).strip()
        if body:
            raw_sections.append((current_section, body))

    chunks: list[DocumentChunk] = []
    idx = 0
    for section_name, body in raw_sections:
        for piece in _split_large_section(body, max_chars=max_chars, overlap_chars=overlap_chars):
            enriched = f"{doc_title} — {section_name}\n{piece}"
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{source_file}#{idx}",
                    source_file=source_file,
                    title=doc_title,
                    section=section_name,
                    text=enriched,
                )
            )
            idx += 1

    return chunks


def load_knowledge_base(
    kb_dir: Path,
    max_chars: int = 900,
    overlap_chars: int = 120,
) -> list[DocumentChunk]:
    """Load and chunk all `.md` and `.txt` files inside `kb_dir`."""
    if not kb_dir.exists():
        raise FileNotFoundError(f"Knowledge base directory not found: {kb_dir}")

    files = sorted(
        p for p in kb_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".txt"}
    )
    all_chunks: list[DocumentChunk] = []
    for path in files:
        content = path.read_text(encoding="utf-8")
        rel_name = path.relative_to(kb_dir).as_posix()
        all_chunks.extend(
            chunk_markdown(
                content=content,
                source_file=rel_name,
                max_chars=max_chars,
                overlap_chars=overlap_chars,
            )
        )
    return all_chunks
