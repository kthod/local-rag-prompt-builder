"""Unit tests for the provider-neutral local embedding adapter."""

from collections.abc import Sequence

import pytest

from rag_prompt_builder.embeddings import (
    ChromaDefaultEmbedder,
    Embedder,
    BgeM3Embedder,
    TokenBoundaryProvider,
)


class FakeEmbeddingFunction:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, texts: list[str]) -> Sequence[Sequence[float]]:
        self.calls.append(texts)
        return [(float(len(text)), 1.5) for text in texts]


class FakeSentenceTransformer:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], bool, bool, bool]] = []
        self.tokenizer = FakeTokenizer()

    def encode(
        self,
        sentences: list[str],
        *,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
        show_progress_bar: bool,
    ) -> Sequence[Sequence[float]]:
        self.calls.append(
            (
                sentences,
                normalize_embeddings,
                convert_to_numpy,
                show_progress_bar,
            )
        )
        return [(float(len(text)), 2.5) for text in sentences]


class FakeTokenizer:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, text: str, **kwargs: object) -> dict[str, object]:
        self.calls.append(text)
        offsets = []
        cursor = 0
        for token in text.split():
            start = text.index(token, cursor)
            end = start + len(token)
            offsets.append((start, end))
            cursor = end
        return {"offset_mapping": offsets}


def test_adapter_satisfies_protocol_and_identifies_model() -> None:
    embedder = ChromaDefaultEmbedder(FakeEmbeddingFunction())

    assert isinstance(embedder, Embedder)
    assert embedder.model_id == "chroma-default:all-MiniLM-L6-v2"


def test_embeds_one_vector_per_text_as_plain_lists() -> None:
    fake = FakeEmbeddingFunction()
    embedder = ChromaDefaultEmbedder(fake)

    vectors = embedder.embed(("alpha", "beta"))

    assert fake.calls == [["alpha", "beta"]]
    assert vectors == [[5.0, 1.5], [4.0, 1.5]]
    assert all(type(value) is float for vector in vectors for value in vector)


def test_empty_batch_returns_without_calling_provider() -> None:
    fake = FakeEmbeddingFunction()

    assert ChromaDefaultEmbedder(fake).embed([]) == []
    assert fake.calls == []


@pytest.mark.parametrize("texts", ["one string", ["valid", "   "]])
def test_rejects_invalid_input(texts: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        ChromaDefaultEmbedder(FakeEmbeddingFunction()).embed(texts)  # type: ignore[arg-type]


def test_rejects_wrong_number_of_vectors() -> None:
    embedder = ChromaDefaultEmbedder(lambda texts: [[1.0, 2.0]])

    with pytest.raises(ValueError, match="one vector per input"):
        embedder.embed(["first", "second"])


@pytest.mark.parametrize(
    "output",
    [
        [[1.0, 2.0], [3.0]],
        [[1.0, 2.0], []],
    ],
)
def test_rejects_inconsistent_or_empty_vectors(output: list[list[float]]) -> None:
    embedder = ChromaDefaultEmbedder(lambda texts: output)

    with pytest.raises(ValueError, match="dimension"):
        embedder.embed(["first", "second"])


def test_multilingual_adapter_identifies_its_embedding_space() -> None:
    embedder = BgeM3Embedder(FakeSentenceTransformer())

    assert isinstance(embedder, Embedder)
    assert isinstance(embedder, TokenBoundaryProvider)
    assert embedder.max_input_tokens == 8_192
    assert embedder.model_id == "sentence-transformers:BAAI/bge-m3:dense:normalized"


def test_multilingual_adapter_preserves_greek_and_normalizes_vectors() -> None:
    fake = FakeSentenceTransformer()
    embedder = BgeM3Embedder(fake)

    vectors = embedder.embed(["Γιατί ακυρώθηκε;", "Το έργο σταμάτησε."])

    assert fake.calls == [
        (
            ["Γιατί ακυρώθηκε;", "Το έργο σταμάτησε."],
            True,
            True,
            False,
        )
    ]
    assert vectors == [[16.0, 2.5], [18.0, 2.5]]


def test_empty_multilingual_batch_does_not_load_or_call_model() -> None:
    fake = FakeSentenceTransformer()

    assert BgeM3Embedder(fake).embed([]) == []
    assert fake.calls == []


def test_multilingual_adapter_exposes_untruncated_token_offsets() -> None:
    fake = FakeSentenceTransformer()
    embedder = BgeM3Embedder(fake)

    offsets = embedder.token_offsets("Alpha βήτα gamma")

    assert offsets == [(0, 5), (6, 10), (11, 16)]
    assert fake.tokenizer.calls == ["Alpha βήτα gamma"]
