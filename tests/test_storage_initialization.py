"""Tests for persistent collection initialization and model compatibility."""

from pathlib import Path
from typing import Any

import pytest

import rag_prompt_builder.storage as storage_module
from rag_prompt_builder.storage import ChromaStore, EmbeddingModelMismatchError


class FakeCollection:
    def __init__(self, metadata: dict[str, str] | None) -> None:
        self.metadata = metadata


class FakeClient:
    def __init__(self, collection: FakeCollection) -> None:
        self.collection = collection
        self.calls: list[dict[str, Any]] = []

    def get_or_create_collection(self, **kwargs: Any) -> FakeCollection:
        self.calls.append(kwargs)
        return self.collection


def test_creates_collection_for_precomputed_cosine_embeddings(tmp_path: Path) -> None:
    collection = FakeCollection({"embedding_model_id": "model-a"})
    client = FakeClient(collection)

    store = ChromaStore(tmp_path / "db", "documents", "model-a", client=client)

    assert store.embedding_model_id == "model-a"
    assert client.calls == [
        {
            "name": "documents",
            "metadata": {"embedding_model_id": "model-a"},
            "configuration": {"hnsw": {"space": "cosine"}},
            "embedding_function": None,
        }
    ]


def test_constructs_local_persistent_client_when_none_is_injected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = FakeClient(FakeCollection({"embedding_model_id": "model-a"}))
    received_paths: list[str] = []

    def fake_persistent_client(*, path: str) -> FakeClient:
        received_paths.append(path)
        return client

    monkeypatch.setattr(storage_module.chromadb, "PersistentClient", fake_persistent_client)

    ChromaStore(tmp_path / "db", "documents", "model-a")

    assert received_paths == [str(tmp_path / "db")]


@pytest.mark.parametrize("metadata", [None, {}, {"embedding_model_id": "model-b"}])
def test_rejects_missing_or_incompatible_model_metadata(
    tmp_path: Path, metadata: dict[str, str] | None
) -> None:
    client = FakeClient(FakeCollection(metadata))

    with pytest.raises(EmbeddingModelMismatchError):
        ChromaStore(tmp_path / "db", "documents", "model-a", client=client)


@pytest.mark.parametrize(
    ("collection_name", "model_id"),
    [("   ", "model-a"), ("documents", "   ")],
)
def test_rejects_blank_identifiers(
    tmp_path: Path, collection_name: str, model_id: str
) -> None:
    client = FakeClient(FakeCollection({}))

    with pytest.raises(ValueError):
        ChromaStore(tmp_path / "db", collection_name, model_id, client=client)

    assert client.calls == []


def test_real_persistent_collection_remembers_model_identity(tmp_path: Path) -> None:
    database_path = tmp_path / "chroma"

    ChromaStore(database_path, "documents", "model-a")
    ChromaStore(database_path, "documents", "model-a")

    with pytest.raises(EmbeddingModelMismatchError):
        ChromaStore(database_path, "documents", "model-b")
