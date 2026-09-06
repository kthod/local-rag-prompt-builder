"""Tests for indexing and prompt-generation orchestration."""

from pathlib import Path
from typing import Any

import pytest

from rag_prompt_builder.config import AppConfig
from rag_prompt_builder.models import Chunk, RetrievedPassage
from rag_prompt_builder.pipeline import RagPipeline


class FakeEmbedder:
    model_id = "fake-model"

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: Any) -> list[list[float]]:
        items = list(texts)
        self.calls.append(items)
        return [[float(len(text)), 1.0] for text in items]


class TokenAwareFakeEmbedder(FakeEmbedder):
    max_input_tokens = 128

    def token_offsets(self, text: str) -> list[tuple[int, int]]:
        offsets = []
        cursor = 0
        for token in text.split():
            start = text.index(token, cursor)
            end = start + len(token)
            offsets.append((start, end))
            cursor = end
        return offsets


class FakeStore:
    def __init__(self, passages: list[RetrievedPassage] | None = None) -> None:
        self.replacements: list[tuple[str | Path, list[Chunk], list[list[float]], int]] = []
        self.queries: list[tuple[list[float], int]] = []
        self.passages = passages or []

    def replace_source(
        self,
        source_path: str | Path,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        batch_size: int,
    ) -> int:
        self.replacements.append((source_path, chunks, embeddings, batch_size))
        return len(chunks)

    def query(
        self,
        embedding: list[float],
        top_k: int,
        source_filename: str | None = None,
    ) -> list[RetrievedPassage]:
        self.queries.append((embedding, top_k))
        return self.passages

    def count(self) -> int:
        return 17


def config() -> AppConfig:
    return AppConfig(
        chunk_size=4,
        chunk_overlap=0,
        embedding_batch_size=2,
        retrieval_candidate_count=3,
        top_k=3,
        max_prompt_context_chars=500,
    )


def test_index_loads_chunks_and_embeds_in_configured_batches(tmp_path: Path) -> None:
    source = tmp_path / "letters.txt"
    source.write_text("abcdefghij", encoding="utf-8")
    embedder = FakeEmbedder()
    store = FakeStore()

    stored = RagPipeline(config(), embedder, store).index_file(source)

    assert stored == 3
    assert embedder.calls == [["abcd", "efgh"], ["ij"]]
    replaced_path, chunks, vectors, batch_size = store.replacements[0]
    assert replaced_path == source
    assert [chunk.text for chunk in chunks] == ["abcd", "efgh", "ij"]
    assert vectors == [[4.0, 1.0], [4.0, 1.0], [2.0, 1.0]]
    assert batch_size == 2


def test_indexing_empty_file_deletes_source_without_embedding(tmp_path: Path) -> None:
    source = tmp_path / "empty.txt"
    source.write_text("", encoding="utf-8")
    embedder = FakeEmbedder()
    store = FakeStore()

    stored = RagPipeline(config(), embedder, store).index_file(source)

    assert stored == 0
    assert embedder.calls == []
    assert store.replacements == [(source, [], [], 2)]


def test_index_uses_document_loader_for_pdf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "manual.pdf"
    loaded_paths: list[str | Path] = []

    def fake_document_loader(path: str | Path) -> str:
        loaded_paths.append(path)
        return "page"

    monkeypatch.setattr(
        "rag_prompt_builder.pipeline.load_document",
        fake_document_loader,
    )
    embedder = FakeEmbedder()
    store = FakeStore()

    stored = RagPipeline(config(), embedder, store).index_file(source)

    assert stored == 1
    assert loaded_paths == [source]
    assert embedder.calls == [["page"]]


def test_index_enforces_embedder_token_limit(tmp_path: Path) -> None:
    source = tmp_path / "many-words.txt"
    source.write_text(
        " ".join(f"word{number}" for number in range(18)),
        encoding="utf-8",
    )
    token_config = AppConfig(
        chunk_size=1_000,
        chunk_overlap=100,
        max_chunk_tokens=5,
        chunk_overlap_tokens=1,
        embedding_batch_size=20,
        retrieval_candidate_count=5,
        top_k=3,
        max_prompt_context_chars=500,
    )
    embedder = TokenAwareFakeEmbedder()
    store = FakeStore()

    RagPipeline(token_config, embedder, store).index_file(source)

    embedded_texts = [text for batch in embedder.calls for text in batch]
    assert len(embedded_texts) > 1
    assert all(len(text.split()) <= 5 for text in embedded_texts)


def test_question_is_embedded_retrieved_and_rendered_as_prompt() -> None:
    retrieved = RetrievedPassage(
        "id-1", "Funding was withdrawn.", "C:/report.txt", "report.txt", 2, 10, 32, 0.1
    )
    embedder = FakeEmbedder()
    store = FakeStore([retrieved])

    prompt = RagPipeline(config(), embedder, store).build_prompt_for_question(
        "Why was it cancelled?"
    )

    assert embedder.calls == [["Why was it cancelled?"]]
    assert store.queries == [([21.0, 1.0], 3)]
    assert "Why was it cancelled?" in prompt
    assert "Funding was withdrawn." in prompt
    assert "[Passage 1]" in prompt


def test_invalid_question_stops_before_embedding() -> None:
    embedder = FakeEmbedder()
    store = FakeStore()

    with pytest.raises(ValueError):
        RagPipeline(config(), embedder, store).build_prompt_for_question("   ")

    assert embedder.calls == []
    assert store.queries == []


def test_source_filter_is_forwarded_to_storage() -> None:
    embedder = FakeEmbedder()
    store = FakeStore()
    source_filters: list[str | None] = []

    def query(
        embedding: list[float],
        top_k: int,
        source_filename: str | None = None,
    ) -> list[RetrievedPassage]:
        source_filters.append(source_filename)
        return []

    store.query = query  # type: ignore[method-assign]
    RagPipeline(config(), embedder, store).retrieve_for_question(
        "What happened?",
        "report.txt",
    )

    assert source_filters == ["report.txt"]


def test_status_delegates_to_store_count() -> None:
    assert RagPipeline(config(), FakeEmbedder(), FakeStore()).status() == 17
