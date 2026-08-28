"""Focused tests for complete overlapping chunk production."""

from pathlib import Path

import pytest

from rag_prompt_builder.chunking import chunk_text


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
