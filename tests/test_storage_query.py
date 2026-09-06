"""Tests for precomputed-vector querying and result conversion."""

from pathlib import Path
from typing import Any

import pytest

from rag_prompt_builder.models import Chunk
from rag_prompt_builder.storage import ChromaStore


def metadata(filename: str, number: int) -> dict[str, str | int]:
    return {
        "source_path": f"C:/documents/{filename}",
        "source_filename": filename,
        "chunk_number": number,
        "start_char": number * 100,
        "end_char": number * 100 + 50,
    }


class QueryCollection:
    metadata = {"embedding_model_id": "model-a"}

    def __init__(self, response: dict[str, Any], count: int) -> None:
        self.response = response
        self.count_value = count
        self.query_calls: list[dict[str, Any]] = []

    def count(self) -> int:
        return self.count_value

    def query(self, **kwargs: Any) -> dict[str, Any]:
        self.query_calls.append(kwargs)
        return self.response


class QueryClient:
    def __init__(self, collection: QueryCollection) -> None:
        self.collection = collection

    def get_or_create_collection(self, **kwargs: Any) -> QueryCollection:
        return self.collection


def make_store(collection: QueryCollection) -> ChromaStore:
    return ChromaStore("unused", "documents", "model-a", QueryClient(collection))


def test_queries_once_and_flattens_first_result_group() -> None:
    collection = QueryCollection(
        response={
            "ids": [["funding-id", "weather-id"]],
            "documents": [["Budget was withdrawn.", "Rain is expected."]],
            "metadatas": [[metadata("report.txt", 2), metadata("weather.txt", 0)]],
            "distances": [[0.12, 0.91]],
        },
        count=2,
    )

    passages = make_store(collection).query([0.25, 0.75], top_k=5)

    assert collection.query_calls == [
        {
            "query_embeddings": [[0.25, 0.75]],
            "n_results": 2,
            "include": ["documents", "metadatas", "distances"],
        }
    ]
    assert [passage.chunk_id for passage in passages] == ["funding-id", "weather-id"]
    assert passages[0].text == "Budget was withdrawn."
    assert passages[0].source_filename == "report.txt"
    assert passages[0].chunk_number == 2
    assert (passages[0].start_char, passages[0].end_char) == (200, 250)
    assert passages[0].distance == pytest.approx(0.12)


def test_empty_collection_returns_without_querying() -> None:
    collection = QueryCollection(response={}, count=0)

    assert make_store(collection).query([1.0, 0.0], top_k=5) == []
    assert collection.query_calls == []


def test_query_can_filter_by_source_filename() -> None:
    collection = QueryCollection(
        response={
            "ids": [["funding-id"]],
            "documents": [["Budget was withdrawn."]],
            "metadatas": [[metadata("report.txt", 2)]],
            "distances": [[0.12]],
        },
        count=2,
    )

    make_store(collection).query(
        [0.25, 0.75],
        top_k=5,
        source_filename="report.txt",
    )

    assert collection.query_calls[0]["where"] == {
        "source_filename": "report.txt"
    }


@pytest.mark.parametrize(
    ("embedding", "top_k"),
    [([], 5), ([1.0], 0), ([1.0], -1)],
)
def test_rejects_invalid_query_inputs(
    embedding: list[float], top_k: int
) -> None:
    collection = QueryCollection(response={}, count=1)

    with pytest.raises(ValueError):
        make_store(collection).query(embedding, top_k)

    assert collection.query_calls == []


def test_real_cosine_query_returns_nearest_passage_first(tmp_path: Path) -> None:
    store = ChromaStore(tmp_path / "chroma", "documents", "model-a")
    source = tmp_path / "report.txt"
    chunks = [
        Chunk("funding", "Funding ended.", str(source.resolve()), source.name, 0, 0, 15),
        Chunk("weather", "Rain is expected.", str(source.resolve()), source.name, 1, 16, 33),
    ]
    store.replace_source(source, chunks, [[1.0, 0.0], [0.0, 1.0]], batch_size=2)

    passages = store.query([1.0, 0.0], top_k=2)

    assert [passage.chunk_id for passage in passages] == ["funding", "weather"]
    assert passages[0].distance == pytest.approx(0.0, abs=1e-6)
    assert passages[0].distance < passages[1].distance
