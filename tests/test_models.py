"""Focused tests for provider-neutral domain models."""

from dataclasses import FrozenInstanceError

import pytest

from rag_prompt_builder.models import Chunk, RetrievedPassage


def test_chunk_preserves_text_and_source_location() -> None:
    chunk = Chunk(
        chunk_id="manual.txt:0:10:42",
        text="The project was cancelled.",
        source_path="documents/manual.txt",
        source_filename="manual.txt",
        chunk_number=0,
        start_char=10,
        end_char=42,
    )

    assert chunk.text == "The project was cancelled."
    assert chunk.source_filename == "manual.txt"
    assert (chunk.start_char, chunk.end_char) == (10, 42)


def test_retrieved_passage_includes_distance() -> None:
    passage = RetrievedPassage(
        chunk_id="manual.txt:0:10:42",
        text="The project was cancelled.",
        source_path="documents/manual.txt",
        source_filename="manual.txt",
        chunk_number=0,
        start_char=10,
        end_char=42,
        distance=0.125,
    )

    assert passage.chunk_id == "manual.txt:0:10:42"
    assert passage.chunk_number == 0
    assert passage.distance == pytest.approx(0.125)


def test_models_are_immutable() -> None:
    chunk = Chunk("id", "text", "source.txt", "source.txt", 0, 0, 4)

    with pytest.raises(FrozenInstanceError):
        chunk.text = "changed"  # type: ignore[misc]
