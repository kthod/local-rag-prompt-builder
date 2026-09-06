"""Provider-neutral embedding contract and local Chroma adapter."""

from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

from chromadb.utils.embedding_functions import DefaultEmbeddingFunction


EmbeddingCallable = Callable[[list[str]], Sequence[Sequence[float]]]


class SentenceTransformerModel(Protocol):
    """The small part of SentenceTransformer used by our adapter."""

    def encode(
        self,
        sentences: list[str],
        *,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
        show_progress_bar: bool,
    ) -> Sequence[Sequence[float]]:
        """Return one vector per sentence."""
        ...


@runtime_checkable
class Embedder(Protocol):
    """Minimal capability required by indexing and retrieval."""

    @property
    def model_id(self) -> str:
        """Return a stable identity suitable for collection metadata."""
        ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed texts in order, returning one vector per input."""
        ...


@runtime_checkable
class TokenBoundaryProvider(Protocol):
    """Expose the tokenizer boundaries needed for safe chunking."""

    @property
    def max_input_tokens(self) -> int:
        """Return the embedding model's maximum sequence length."""
        ...

    def token_offsets(self, text: str) -> list[tuple[int, int]]:
        """Return source character offsets for every content token."""
        ...


class ChromaDefaultEmbedder:
    """Adapt Chroma's local ONNX MiniLM embedding function."""

    MODEL_ID = "chroma-default:all-MiniLM-L6-v2"

    def __init__(self, function: EmbeddingCallable | None = None) -> None:
        self._function = (
            function if function is not None else DefaultEmbeddingFunction()
        )

    @property
    def model_id(self) -> str:
        return self.MODEL_ID

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return _embed_with(self._function, texts)


class BgeM3Embedder:
    """Embed multilingual documents with the local BGE-M3 dense model."""

    MODEL_NAME = "BAAI/bge-m3"
    MODEL_ID = "sentence-transformers:BAAI/bge-m3:dense:normalized"
    MAX_INPUT_TOKENS = 8_192

    def __init__(self, model: SentenceTransformerModel | None = None) -> None:
        # Loading is deliberately lazy: `status` needs the ID, not model weights.
        self._model = model

    @property
    def model_id(self) -> str:
        return self.MODEL_ID

    @property
    def max_input_tokens(self) -> int:
        return self.MAX_INPUT_TOKENS

    def _get_model(self) -> SentenceTransformerModel:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.MODEL_NAME)

        return self._model

    def token_offsets(self, text: str) -> list[tuple[int, int]]:
        """Tokenize without truncation so the chunker can enforce the limit."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        if not text:
            return []

        model = self._get_model()
        tokenizer = getattr(model, "tokenizer", None)

        if tokenizer is None:
            raise TypeError("Sentence-transformer model does not expose a tokenizer")

        encoded: Any = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
            verbose=False,
        )
        raw_offsets = encoded["offset_mapping"]

        return [
            (int(start), int(end))
            for start, end in raw_offsets
            if int(end) > int(start)
        ]

    def _encode(self, texts: list[str]) -> Sequence[Sequence[float]]:
        return self._get_model().encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return _embed_with(self._encode, texts)


def _embed_with(
    function: EmbeddingCallable,
    texts: Sequence[str],
) -> list[list[float]]:
    """Validate provider-neutral inputs and normalize provider outputs."""
    if isinstance(texts, (str, bytes)):
        raise TypeError("texts must be a sequence of strings, not a single string")

    items = list(texts)

    if not items:
        return []

    for item in items:
        if not isinstance(item, str):
            raise TypeError("Every input must be a string")

        if not item.strip():
            raise ValueError("Input strings cannot be empty or whitespace-only")

    raw_vectors = function(items)

    vectors = [
        [float(coordinate) for coordinate in vector]
        for vector in raw_vectors
    ]

    if len(vectors) != len(items):
        raise ValueError("Embedding function must return one vector per input")

    if any(len(vector) == 0 for vector in vectors):
        raise ValueError("Embedding vectors must have a non-zero dimension")

    expected_dimension = len(vectors[0])

    if any(len(vector) != expected_dimension for vector in vectors):
        raise ValueError("All embedding vectors must have the same dimension")

    return vectors
