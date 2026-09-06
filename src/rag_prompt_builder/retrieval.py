"""Coordinate question embedding with vector-store retrieval."""

from rag_prompt_builder.embeddings import Embedder
from rag_prompt_builder.models import RetrievedPassage
from rag_prompt_builder.storage import ChromaStore


def retrieve_passages(
    question: str,
    embedder: Embedder,
    store: ChromaStore,
    top_k: int,
    source_filename: str | None = None,
) -> list[RetrievedPassage]:
    """Embed one question and retrieve its closest stored passages."""
    if not question.strip():
        raise ValueError("question must not be empty or whitespace-only")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    question_vector = embedder.embed([question])[0]
    return store.query(question_vector, top_k, source_filename)
