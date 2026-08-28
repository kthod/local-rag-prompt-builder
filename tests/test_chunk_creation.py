"""Focused tests for chunk metadata and stable identifiers."""

from pathlib import Path

import pytest

from rag_prompt_builder.chunking import build_chunk


def test_builds_chunk_with_normalized_source_metadata(tmp_path: Path) -> None:
    source = tmp_path / "documents" / "notes.txt"
    chunk = build_chunk("prefix useful passage suffix", source, 3, 7, 21)

    assert chunk.text == "useful passage"
    assert chunk.source_path == str(source.resolve())
    assert chunk.source_filename == "notes.txt"
    assert chunk.chunk_number == 3
    assert (chunk.start_char, chunk.end_char) == (7, 21)


def test_chunk_id_is_stable(tmp_path: Path) -> None:
    source = tmp_path / "notes.txt"

    first = build_chunk("same text", source, 0, 0, 9)
    second = build_chunk("same text", source, 0, 0, 9)

    assert first.chunk_id == second.chunk_id
    assert len(first.chunk_id) == 64


def test_chunk_id_changes_with_source_text_or_location(tmp_path: Path) -> None:
    source = tmp_path / "notes.txt"
    baseline = build_chunk("alpha beta", source, 0, 0, 5)

    assert build_chunk("omega beta", source, 0, 0, 5).chunk_id != baseline.chunk_id
    assert build_chunk("alpha beta", source, 1, 6, 10).chunk_id != baseline.chunk_id
    assert build_chunk("alpha beta", tmp_path / "other.txt", 0, 0, 5).chunk_id != baseline.chunk_id


@pytest.mark.parametrize(
    ("start", "end"),
    [(-1, 2), (2, 2), (3, 2), (0, 4)],
)
def test_rejects_invalid_chunk_ranges(start: int, end: int) -> None:
    with pytest.raises(ValueError):
        build_chunk("abc", "source.txt", 0, start, end)


def test_rejects_whitespace_only_chunk() -> None:
    with pytest.raises(ValueError):
        build_chunk("   ", "source.txt", 0, 0, 3)


def test_rejects_negative_chunk_number() -> None:
    with pytest.raises(ValueError):
        build_chunk("text", "source.txt", -1, 0, 4)
