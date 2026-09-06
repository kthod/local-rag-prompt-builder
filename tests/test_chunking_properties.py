"""Document-level invariants for boundary-aware overlapping chunking."""

from pathlib import Path

import pytest

from rag_prompt_builder.chunking import chunk_text, normalize_line_endings


@pytest.mark.parametrize(
    "text",
    [
        "abcdefghijklmnopqrstuvwxyz",
        "First sentence. Second sentence is longer. Third sentence ends here.",
        "First paragraph.\n\nSecond paragraph has more material.\n\nFinal paragraph.",
        "Πρώτη πρόταση· Δεύτερη πρόταση είναι μεγαλύτερη. Τρίτη πρόταση.",
        "alpha\r\nbeta\rgamma\n\ndelta",
        "A\n\nB\n\nC\n\nD",
    ],
)
def test_chunks_cover_normalized_document_without_gaps(
    text: str,
    tmp_path: Path,
) -> None:
    """Every source character must be represented by at least one chunk."""
    chunk_size = 24
    chunks = chunk_text(text, tmp_path / "document.txt", chunk_size, overlap=7)
    normalized = normalize_line_endings(text)

    assert chunks
    assert chunks[0].start_char == 0
    assert chunks[-1].end_char == len(normalized)

    for number, chunk in enumerate(chunks):
        assert chunk.chunk_number == number
        assert chunk.text == normalized[chunk.start_char : chunk.end_char]
        assert 0 < len(chunk.text) <= chunk_size

    for current, following in zip(chunks, chunks[1:]):
        assert current.start_char < following.start_char
        assert following.start_char <= current.end_char

        if any(character.isspace() for character in normalized):
            start = following.start_char
            assert not (
                normalized[start - 1].isalnum()
                and normalized[start].isalnum()
            )


def test_overlap_preserves_a_fact_split_at_a_hard_boundary(tmp_path: Path) -> None:
    """A phrase near a hard cut should occur intact in an adjacent chunk."""
    text = (
        "prefix words are here funding gap remains after review "
        "and more details follow"
    )

    chunks = chunk_text(text, tmp_path / "fact.txt", chunk_size=30, overlap=8)

    assert any("funding gap" in chunk.text for chunk in chunks)
    assert chunks[-1].end_char == len(text)


def test_natural_boundaries_do_not_create_excessive_overlap(tmp_path: Path) -> None:
    text = " ".join(f"word{number}" for number in range(200))
    configured_overlap = 40
    chunks = chunk_text(text, tmp_path / "words.txt", 160, configured_overlap)

    overlaps = [
        current.end_char - following.start_char
        for current, following in zip(chunks, chunks[1:])
    ]

    assert overlaps
    assert all(overlap <= configured_overlap * 1.5 for overlap in overlaps)
