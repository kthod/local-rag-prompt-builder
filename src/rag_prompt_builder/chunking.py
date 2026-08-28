"""Boundary-aware, overlapping text chunking."""

import hashlib
import re
from pathlib import Path

from rag_prompt_builder.models import Chunk


# Includes the ASCII/Unicode Greek question mark and the Greek ano teleia.
_SENTENCE_END = re.compile(r"[.!?;\u037e\u0387](?=\s|$)")


def normalize_line_endings(text: str) -> str:
    """Convert CRLF and CR line endings to LF."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def find_preferred_end(text: str, start: int, hard_end: int) -> int:
    """Choose an exclusive chunk end no later than ``hard_end``."""
    if not 0 <= start < hard_end <= len(text):
        raise ValueError("Expected 0 <= start < hard_end <= len(text)")

    if hard_end == len(text):
        return len(text)

    paragraph_end = text.rfind("\n\n", start + 1, hard_end)
    if paragraph_end != -1:
        return paragraph_end + 2

    last_match = None
    for match in _SENTENCE_END.finditer(text, start, hard_end):
        last_match = match

    if last_match is not None:
        return last_match.end()

    return hard_end


def build_chunk(
    text: str,
    source_path: str | Path,
    chunk_number: int,
    start: int,
    end: int,
    ) -> Chunk:
    if not 0 <= start < end <= len(text):
        raise ValueError("Expected 0 <= start < end <= len(text)")

    if chunk_number < 0:
        raise ValueError("chunk_number must be non-negative")

    chunk_text = text[start:end]

    if not chunk_text.strip():
        raise ValueError("Chunk cannot contain only whitespace")

    resolved_source = Path(source_path).resolve()

    payload = (
        f"{resolved_source}\0{start}\0{end}\0{chunk_text}"
    ).encode("utf-8")

    chunk_id = hashlib.sha256(payload).hexdigest()

    return Chunk(
        chunk_id=chunk_id,
        text=chunk_text,
        source_path=str(resolved_source),
        source_filename=resolved_source.name,
        chunk_number=chunk_number,
        start_char=start,
        end_char=end,
    )


def chunk_text(
    text: str,
    source_path: str | Path,
    chunk_size: int,
    overlap: int,
) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0:
        raise ValueError("overlap must be non-negative")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    normalized_text = normalize_line_endings(text)

    if not normalized_text.strip():
        return []

    chunks = []
    start = 0
    document_length = len(normalized_text)

    while start < document_length:
        hard_end = min(start + chunk_size, document_length)
        end = find_preferred_end(normalized_text, start, hard_end)

        candidate = normalized_text[start:end]

        if candidate.strip():
            chunk = build_chunk(
                text=normalized_text,
                source_path=source_path,
                chunk_number=len(chunks),
                start=start,
                end=end,
            )
            chunks.append(chunk)

        if end == document_length:
            break

        proposed_start = end - overlap

        if proposed_start <= start:
            start = end
        else:
            start = proposed_start

    return chunks
