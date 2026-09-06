"""Focused tests for complete overlapping chunk production."""

from pathlib import Path
import re

import pytest

from rag_prompt_builder.chunking import chunk_text


def whitespace_token_offsets(text: str) -> list[tuple[int, int]]:
    return [match.span() for match in re.finditer(r"\S+", text)]


def test_uses_hard_boundaries_with_exact_overlap(tmp_path: Path) -> None:
    chunks = chunk_text("abcdefghij", tmp_path / "letters.txt", 4, 1)

    assert [chunk.text for chunk in chunks] == ["abcd", "defg", "ghij"]
    assert [chunk.start_char for chunk in chunks] == [0, 3, 6]
    assert [chunk.end_char for chunk in chunks] == [4, 7, 10]
    assert chunks[0].text[-1:] == chunks[1].text[:1]
    assert chunks[1].text[-1:] == chunks[2].text[:1]


def test_normalizes_before_recording_metadata(tmp_path: Path) -> None:
    source = tmp_path / "mixed-lines.txt"
    chunks = chunk_text("one\r\ntwo\rthree", source, 100, 10)

    assert len(chunks) == 1
    assert chunks[0].text == "one\ntwo\nthree"
    assert chunks[0].source_path == str(source.resolve())
    assert chunks[0].source_filename == "mixed-lines.txt"
    assert (chunks[0].start_char, chunks[0].end_char) == (0, 13)


@pytest.mark.parametrize("text", ["", "   \t", "\r\n\r\n"])
def test_empty_or_whitespace_only_input_produces_no_chunks(text: str) -> None:
    assert chunk_text(text, "empty.txt", 100, 10) == []


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (-1, 0), (4, -1), (4, 4), (4, 5)],
)
def test_rejects_invalid_chunk_settings(chunk_size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_text("some text", "source.txt", chunk_size, overlap)


def test_short_boundary_never_stalls_or_creates_empty_chunks(tmp_path: Path) -> None:
    chunks = chunk_text("A\n\nB\n\nC\n\nD", tmp_path / "short.txt", 5, 4)

    assert [chunk.chunk_number for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.text.strip() for chunk in chunks)
    assert all(
        current.start_char < following.start_char
        for current, following in zip(chunks, chunks[1:])
    )
    assert chunks[-1].end_char == len("A\n\nB\n\nC\n\nD")


def test_token_aware_chunks_never_exceed_model_limit(tmp_path: Path) -> None:
    text = " ".join(f"word{number}" for number in range(30))

    chunks = chunk_text(
        text,
        tmp_path / "tokens.txt",
        chunk_size=1_000,
        overlap=100,
        max_tokens=8,
        token_overlap=2,
        token_offsets=whitespace_token_offsets,
    )

    assert len(chunks) > 1
    assert all(len(whitespace_token_offsets(chunk.text)) <= 8 for chunk in chunks)
    assert chunks[0].start_char == 0
    assert chunks[-1].end_char == len(text)

    for current, following in zip(chunks, chunks[1:]):
        overlap_text = text[following.start_char : current.end_char]
        assert 1 <= len(whitespace_token_offsets(overlap_text)) <= 4


def test_pdf_page_markers_are_hard_chunk_boundaries(tmp_path: Path) -> None:
    page_two_marker = "--- PDF PAGE 2 ---"
    text = (
        "--- PDF PAGE 1 ---\n\nFirst page content.\n\n"
        f"{page_two_marker}\n\nSecond page content."
    )

    chunks = chunk_text(text, tmp_path / "manual.pdf", 1_000, 100)

    assert len(chunks) == 2
    assert page_two_marker not in chunks[0].text
    assert chunks[1].text.startswith(page_two_marker)
    assert chunks[0].end_char == chunks[1].start_char


def test_token_chunking_requires_complete_settings() -> None:
    with pytest.raises(ValueError, match="must be supplied together"):
        chunk_text(
            "some text",
            "source.txt",
            100,
            10,
            max_tokens=20,
        )
