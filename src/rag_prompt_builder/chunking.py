"""Boundary-aware, overlapping text chunking."""

import hashlib
import re
from collections.abc import Callable, Sequence
from pathlib import Path

from rag_prompt_builder.models import Chunk


# Includes the ASCII/Unicode Greek question mark and the Greek ano teleia.
_SENTENCE_END = re.compile(r"[.!?;\u037e\u0387](?=\s|$)")
_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n+")
_PDF_PAGE_MARKER = re.compile(r"(?m)^--- PDF PAGE \d+ ---$")

TokenOffsetProvider = Callable[[str], Sequence[tuple[int, int]]]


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


def _find_preferred_start_in_window(
    text: str,
    current_start: int,
    previous_end: int,
    target: int,
    lower: int,
    upper: int,
) -> int:
    """Choose the best paragraph, sentence, or word start in one window."""
    lower = max(current_start + 1, lower)
    upper = min(previous_end - 1, upper)

    if lower > upper:
        return previous_end

    target = min(max(target, lower), upper)

    def skip_whitespace(position: int) -> int:
        while position < previous_end and text[position].isspace():
            position += 1
        return position

    paragraph_starts = []
    for match in _PARAGRAPH_BREAK.finditer(text, max(0, lower - 2), upper + 1):
        candidate = skip_whitespace(match.end())
        if lower <= candidate <= upper:
            paragraph_starts.append(candidate)

    if paragraph_starts:
        return min(paragraph_starts, key=lambda position: abs(position - target))

    sentence_starts = []
    for match in _SENTENCE_END.finditer(text, max(0, lower - 1), upper + 1):
        candidate = skip_whitespace(match.end())
        if lower <= candidate <= upper:
            sentence_starts.append(candidate)

    if sentence_starts:
        return min(sentence_starts, key=lambda position: abs(position - target))

    word_starts = []

    backward = target
    while backward > lower and not text[backward - 1].isspace():
        backward -= 1
    if backward >= lower and text[backward - 1].isspace():
        word_starts.append(skip_whitespace(backward))

    forward = target
    while forward < upper and not text[forward].isspace():
        forward += 1
    forward = skip_whitespace(forward)
    if forward <= upper:
        word_starts.append(forward)

    valid_word_starts = [
        position
        for position in word_starts
        if current_start < position < previous_end
    ]
    if valid_word_starts:
        return min(valid_word_starts, key=lambda position: abs(position - target))

    # A single token can be longer than the bounded search window. Retaining
    # the exact overlap is safer than creating an unbounded overlap or a gap.
    return target


def find_preferred_start(
    text: str,
    current_start: int,
    previous_end: int,
    overlap: int,
) -> int:
    """Choose a coherent next start while keeping overlap tightly bounded.

    Paragraph and sentence starts within a bounded distance on either side of
    the target are preferred. A word boundary is used as the fallback. For
    normal application settings the adjustment is at most half the requested
    overlap; a small 32-character window keeps test-sized overlaps useful.
    """
    if not 0 <= current_start < previous_end <= len(text):
        raise ValueError(
            "Expected 0 <= current_start < previous_end <= len(text)"
        )

    if overlap < 0:
        raise ValueError("overlap must be non-negative")

    if overlap == 0:
        return previous_end

    target = previous_end - overlap

    if target <= current_start:
        return previous_end

    adjustment = max(32, overlap // 2)
    lower = target - adjustment
    upper = target + adjustment

    return _find_preferred_start_in_window(
        text,
        current_start,
        previous_end,
        target,
        lower,
        upper,
    )


def _validated_token_offsets(
    text: str,
    offsets: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Validate tokenizer offsets before using them as source coordinates."""
    validated: list[tuple[int, int]] = []
    previous_start = -1

    for start, end in offsets:
        if not 0 <= start < end <= len(text):
            raise ValueError("Token offsets must fall inside the supplied text")
        if start < previous_start:
            raise ValueError("Token offsets must be ordered")
        validated.append((start, end))
        previous_start = start

    return validated


def _find_token_overlap_start(
    text: str,
    current_start: int,
    previous_end: int,
    offsets: Sequence[tuple[int, int]],
    overlap_tokens: int,
) -> int:
    """Choose a coherent start near a requested number of overlap tokens."""
    if overlap_tokens == 0 or len(offsets) < 2:
        return previous_end

    desired_overlap = min(overlap_tokens, len(offsets) - 1)
    tolerance = max(2, desired_overlap // 4)
    largest_overlap = min(len(offsets) - 1, desired_overlap + tolerance)
    smallest_overlap = max(1, desired_overlap - tolerance)

    target_index = len(offsets) - desired_overlap
    lower_index = len(offsets) - largest_overlap
    upper_index = len(offsets) - smallest_overlap

    target = current_start + offsets[target_index][0]
    lower = current_start + offsets[lower_index][0]
    upper = current_start + offsets[upper_index][0]

    return _find_preferred_start_in_window(
        text,
        current_start,
        previous_end,
        target,
        lower,
        upper,
    )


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
    *,
    max_tokens: int | None = None,
    token_overlap: int | None = None,
    token_offsets: TokenOffsetProvider | None = None,
) -> list[Chunk]:
    """Split text without exceeding configured character or token limits."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0:
        raise ValueError("overlap must be non-negative")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    token_settings = (max_tokens, token_overlap, token_offsets)
    token_aware = all(setting is not None for setting in token_settings)

    if any(setting is not None for setting in token_settings) and not token_aware:
        raise ValueError(
            "max_tokens, token_overlap, and token_offsets must be supplied together"
        )

    if token_aware:
        assert max_tokens is not None
        assert token_overlap is not None
        assert token_offsets is not None

        if max_tokens <= 0:
            raise ValueError("max_tokens must be greater than zero")
        if token_overlap < 0:
            raise ValueError("token_overlap must be non-negative")
        if token_overlap >= max_tokens:
            raise ValueError("token_overlap must be smaller than max_tokens")

    normalized_text = normalize_line_endings(text)

    if not normalized_text.strip():
        return []

    chunks = []
    start = 0
    previous_end = 0
    document_length = len(normalized_text)

    while start < document_length:
        character_hard_end = min(start + chunk_size, document_length)
        next_page = _PDF_PAGE_MARKER.search(
            normalized_text,
            start + 1,
            character_hard_end,
        )
        page_boundary = next_page.start() if next_page is not None else None
        hard_end = (
            min(character_hard_end, page_boundary)
            if page_boundary is not None
            else character_hard_end
        )
        ends_at_page_boundary = page_boundary is not None
        candidate_token_offsets: list[tuple[int, int]] = []

        if token_aware:
            assert max_tokens is not None
            assert token_offsets is not None

            tokenized_text = normalized_text[start:hard_end]
            candidate_token_offsets = _validated_token_offsets(
                tokenized_text,
                token_offsets(tokenized_text),
            )

            if len(candidate_token_offsets) > max_tokens:
                hard_end = start + candidate_token_offsets[max_tokens - 1][1]
                candidate_token_offsets = candidate_token_offsets[:max_tokens]
                ends_at_page_boundary = False

        boundary_search_start = max(start, previous_end)

        if ends_at_page_boundary and hard_end == page_boundary:
            end = hard_end
        elif boundary_search_start >= hard_end:
            end = hard_end
        else:
            end = find_preferred_end(
                normalized_text,
                boundary_search_start,
                hard_end,
            )

        if token_aware:
            assert max_tokens is not None
            assert token_offsets is not None

            # A tokenizer can split the final token differently after the
            # candidate substring is shortened. Re-tokenize until the exact
            # stored text—not just its larger source window—fits the model.
            exact_text = normalized_text[start:end]
            exact_offsets = _validated_token_offsets(
                exact_text,
                token_offsets(exact_text),
            )

            while len(exact_offsets) > max_tokens:
                smaller_end = start + exact_offsets[max_tokens - 1][1]
                if smaller_end >= end:
                    smaller_end = end - 1
                end = smaller_end
                ends_at_page_boundary = False
                exact_text = normalized_text[start:end]
                exact_offsets = _validated_token_offsets(
                    exact_text,
                    token_offsets(exact_text),
                )

            candidate_token_offsets = exact_offsets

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

        if ends_at_page_boundary and end == page_boundary:
            # A passage should never mix the tail of one PDF page with the
            # heading or opening text of the next one.
            next_start = end
        elif token_aware:
            assert token_overlap is not None

            relative_end = end - start
            actual_token_offsets = [
                offset
                for offset in candidate_token_offsets
                if offset[1] <= relative_end
            ]
            next_start = _find_token_overlap_start(
                normalized_text,
                current_start=start,
                previous_end=end,
                offsets=actual_token_offsets,
                overlap_tokens=token_overlap,
            )
        else:
            next_start = find_preferred_start(
                normalized_text,
                current_start=start,
                previous_end=end,
                overlap=overlap,
            )

        # Boundary alignment may move backwards. Preserve the hard chunk-size
        # guarantee and forward progress even with unusually large overlaps.
        if end - next_start >= chunk_size:
            next_start = end - overlap

        previous_end = end
        start = next_start

    return chunks
