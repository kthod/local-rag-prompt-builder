"""Central application configuration and validation."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Settings shared by the indexing and prompt-building workflows."""

    database_path: Path = Path(".rag-data/chroma")
    # Keep BGE-M3 vectors separate from the previous multilingual MiniLM space.
    collection_name: str = "rag_documents_bge_m3_4096"
    chunk_size: int = 50_000
    chunk_overlap: int = 6_00
    # BGE-M3 supports 8,192 tokens. A smaller retrieval unit stays more focused.
    max_chunk_tokens: int = 4_096
    chunk_overlap_tokens: int = 512
    # BGE-M3 is much larger than MiniLM; keep local CPU/GPU memory use moderate.
    embedding_batch_size: int = 1
    retrieval_candidate_count: int = 50
    top_k: int = 6
    max_prompt_context_chars: int = 150_000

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

        if self.max_chunk_tokens <= 0:
            raise ValueError("max_chunk_tokens must be greater than zero")

        if self.chunk_overlap_tokens < 0:
            raise ValueError("chunk_overlap_tokens must be zero or greater")

        if self.chunk_overlap_tokens >= self.max_chunk_tokens:
            raise ValueError(
                "chunk_overlap_tokens must be strictly smaller than max_chunk_tokens"
            )

        if self.embedding_batch_size <= 0:
            raise ValueError("embedding_batch_size must be greater than zero")

        if self.retrieval_candidate_count <= 0:
            raise ValueError("retrieval_candidate_count must be greater than zero")

        if self.top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        if self.top_k > self.retrieval_candidate_count:
            raise ValueError(
                "top_k must not exceed retrieval_candidate_count"
            )

        if self.max_prompt_context_chars <= 0:
            raise ValueError("max_prompt_context_chars must be greater than zero")
