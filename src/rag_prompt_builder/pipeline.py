"""Orchestrate indexing and prompt-generation workflows."""

from pathlib import Path

from rag_prompt_builder.chunking import chunk_text
from rag_prompt_builder.config import AppConfig
from rag_prompt_builder.embeddings import Embedder
from rag_prompt_builder.loading import load_text_file
from rag_prompt_builder.prompting import build_prompt
from rag_prompt_builder.retrieval import retrieve_passages
from rag_prompt_builder.storage import ChromaStore


class RagPipeline:
    """Connect components without taking over their individual responsibilities."""

    def __init__(
        self,
        config: AppConfig,
        embedder: Embedder,
        store: ChromaStore,
    ) -> None:
        self._config = config
        self._embedder = embedder
        self._store = store

    def index_file(self, source_path: str | Path) -> int:
        """Index one UTF-8 source and return its newly stored chunk count."""
        text = load_text_file(source_path)

        chunks = chunk_text(
            text,
            source_path,
            self._config.chunk_size,
            self._config.chunk_overlap,
        )

        embeddings: list[list[float]] = []
        batch_size = self._config.embedding_batch_size

        for start in range(0, len(chunks), batch_size):
            chunk_batch = chunks[start : start + batch_size]
            text_batch = [chunk.text for chunk in chunk_batch]

            batch_embeddings = self._embedder.embed(text_batch)
            embeddings.extend(batch_embeddings)

        return self._store.replace_source(
            source_path,
            chunks,
            embeddings,
            batch_size,
        )

    def build_prompt_for_question(self, question: str) -> str:
        """Retrieve evidence and return a full prompt, never an LLM answer."""
        passages = retrieve_passages(
            question,
            self._embedder,
            self._store,
            self._config.top_k,
        )

        return build_prompt(
            question,
            passages,
            self._config.max_prompt_context_chars,
        )

    def status(self) -> int:
        """Return the number of currently indexed chunks."""
        return self._store.count()
