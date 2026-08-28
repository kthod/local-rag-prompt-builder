"""Central application configuration and validation."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Settings shared by the indexing and prompt-building workflows."""

    database_path: Path = Path(".rag-data/chroma")
    # Keep multilingual vectors separate from the earlier English-only collection.
    collection_name: str = "rag_documents_multilingual"
    chunk_size: int = 1_200
    chunk_overlap: int = 200
    embedding_batch_size: int = 32
    top_k: int = 5
    max_prompt_context_chars: int = 12_000

    def __post_init__(self) -> None:
        """Reject unusable settings immediately after construction."""
        if not isinstance(self.collection_name, str) or not self.collection_name.strip():
            raise ValueError("collection_name must not be empty or whitespace-only")

        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")

        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap must be zero or greater")

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly smaller than chunk_size")

        if self.embedding_batch_size <= 0:
            raise ValueError("embedding_batch_size must be greater than zero")

        if self.top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        if self.max_prompt_context_chars <= 0:
            raise ValueError("max_prompt_context_chars must be greater than zero")
