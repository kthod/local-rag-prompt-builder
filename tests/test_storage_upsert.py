"""Tests for source-scoped replacement and batched Chroma upserts."""

import hashlib
from pathlib import Path
from typing import Any

import pytest

from rag_prompt_builder.models import Chunk
from rag_prompt_builder.storage import ChromaStore


class RecordingCollection:
    metadata = {"embedding_model_id": "model-a"}

    def __init__(self) -> None:
        self.deletes: list[dict[str, Any]] = []
        self.upserts: list[dict[str, Any]] = []

    def delete(self, **kwargs: Any) -> None:
        self.deletes.append(kwargs)

    def upsert(self, **kwargs: Any) -> None:
        self.upserts.append(kwargs)

    def count(self) -> int:
        return 0


class RecordingClient:
    def __init__(self, collection: RecordingCollection) -> None:
        self.collection = collection

    def get_or_create_collection(self, **kwargs: Any) -> RecordingCollection:
        return self.collection


def make_chunk(source: Path, number: int, text: str) -> Chunk:
    start = number * 10
    source_key = hashlib.sha256(
        str(source.resolve()).encode("utf-8")
    ).hexdigest()[:12]
    return Chunk(
        chunk_id=f"{source_key}:chunk-{number}",
        text=text,
        source_path=str(source.resolve()),
        source_filename=source.name,
        chunk_number=number,
        start_char=start,
        end_char=start + len(text),
    )


def make_store(collection: RecordingCollection) -> ChromaStore:
    return ChromaStore("unused", "documents", "model-a", RecordingClient(collection))


def test_deletes_source_then_upserts_complete_batches(tmp_path: Path) -> None:
    source = tmp_path / "report.txt"
    chunks = [
        make_chunk(source, 0, "first"),
        make_chunk(source, 1, "second"),
        make_chunk(source, 2, "third"),
    ]
    collection = RecordingCollection()

    stored = make_store(collection).replace_source(
        source, chunks, [[1.0, 0.0], [0.8, 0.2], [0.0, 1.0]], batch_size=2
    )

    assert stored == 3
    assert collection.deletes == [
        {"where": {"source_path": str(source.resolve())}}
    ]
    assert [call["ids"] for call in collection.upserts] == [
        [chunks[0].chunk_id, chunks[1].chunk_id],
        [chunks[2].chunk_id],
    ]
    assert collection.upserts[0]["documents"] == ["first", "second"]
    assert collection.upserts[0]["embeddings"] == [[1.0, 0.0], [0.8, 0.2]]
    assert collection.upserts[0]["metadatas"][0] == {
        "source_path": str(source.resolve()),
        "source_filename": "report.txt",
        "chunk_number": 0,
        "start_char": 0,
        "end_char": 5,
    }


def test_empty_replacement_only_deletes_old_source(tmp_path: Path) -> None:
    source = tmp_path / "empty.txt"
    collection = RecordingCollection()

    stored = make_store(collection).replace_source(source, [], [], batch_size=4)

    assert stored == 0
    assert collection.deletes == [
        {"where": {"source_path": str(source.resolve())}}
    ]
    assert collection.upserts == []


def test_validates_counts_before_mutating(tmp_path: Path) -> None:
    source = tmp_path / "report.txt"
    collection = RecordingCollection()

    with pytest.raises(ValueError, match="same number"):
        make_store(collection).replace_source(
            source, [make_chunk(source, 0, "text")], [], batch_size=4
        )

    assert collection.deletes == []


@pytest.mark.parametrize("batch_size", [0, -1])
def test_rejects_invalid_batch_size_before_mutating(
    tmp_path: Path, batch_size: int
) -> None:
    collection = RecordingCollection()

    with pytest.raises(ValueError):
        make_store(collection).replace_source(tmp_path / "x.txt", [], [], batch_size)

    assert collection.deletes == []


def test_rejects_mixed_sources_before_mutating(tmp_path: Path) -> None:
    requested = tmp_path / "requested.txt"
    collection = RecordingCollection()

    with pytest.raises(ValueError, match="same source"):
        make_store(collection).replace_source(
            requested,
            [make_chunk(tmp_path / "other.txt", 0, "text")],
            [[1.0, 0.0]],
            batch_size=4,
        )

    assert collection.deletes == []


def test_rejects_duplicate_ids_before_mutating(tmp_path: Path) -> None:
    source = tmp_path / "report.txt"
    duplicate = make_chunk(source, 0, "same")
    collection = RecordingCollection()

    with pytest.raises(ValueError, match="unique"):
        make_store(collection).replace_source(
            source, [duplicate, duplicate], [[1.0], [1.0]], batch_size=4
        )

    assert collection.deletes == []


@pytest.mark.parametrize(
    "embeddings",
    [
        [[1.0, 2.0], []],
        [[1.0, 2.0], [3.0]],
    ],
)
def test_rejects_invalid_vector_dimensions_before_mutating(
    tmp_path: Path, embeddings: list[list[float]]
) -> None:
    source = tmp_path / "report.txt"
    chunks = [make_chunk(source, 0, "first"), make_chunk(source, 1, "second")]
    collection = RecordingCollection()

    with pytest.raises(ValueError, match="dimension"):
        make_store(collection).replace_source(source, chunks, embeddings, batch_size=4)

    assert collection.deletes == []


def test_real_reindex_preserves_unrelated_source(tmp_path: Path) -> None:
    store = ChromaStore(tmp_path / "chroma", "documents", "model-a")
    source_a = tmp_path / "a.txt"
    source_b = tmp_path / "b.txt"

    store.replace_source(
        source_a,
        [make_chunk(source_a, 0, "old A1"), make_chunk(source_a, 1, "old A2")],
        [[1.0, 0.0], [0.9, 0.1]],
        batch_size=2,
    )
    store.replace_source(
        source_b,
        [make_chunk(source_b, 0, "keep B")],
        [[0.0, 1.0]],
        batch_size=2,
    )
    store.replace_source(
        source_a,
        [make_chunk(source_a, 0, "new A")],
        [[0.8, 0.2]],
        batch_size=2,
    )

    assert store.count() == 2
    result_a = store._collection.get(where={"source_path": str(source_a.resolve())})
    result_b = store._collection.get(where={"source_path": str(source_b.resolve())})
    assert result_a["documents"] == ["new A"]
    assert result_b["documents"] == ["keep B"]
