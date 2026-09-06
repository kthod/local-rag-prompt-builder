"""Orchestrate indexing and prompt-generation workflows."""

from pathlib import Path

from rag_prompt_builder.chunking import chunk_text
from rag_prompt_builder.config import AppConfig
from rag_prompt_builder.embeddings import Embedder, TokenBoundaryProvider
from rag_prompt_builder.loading import load_document
from rag_prompt_builder.models import RetrievedPassage
from rag_prompt_builder.prompting import build_prompt
from rag_prompt_builder.ranking import rerank_passages, select_diverse_passages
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
        """Index one supported source and return its newly stored chunk count."""
        text = load_document(source_path)

        if isinstance(self._embedder, TokenBoundaryProvider):
            # Reserve two positions for the transformer's special tokens.
            model_content_limit = max(1, self._embedder.max_input_tokens - 2)
            max_tokens = min(
                self._config.max_chunk_tokens,
                model_content_limit,
            )
            token_overlap = min(
                self._config.chunk_overlap_tokens,
                max_tokens - 1,
            )
            chunks = chunk_text(
                text,
                source_path,
                self._config.chunk_size,
                self._config.chunk_overlap,
                max_tokens=max_tokens,
                token_overlap=token_overlap,
                token_offsets=self._embedder.token_offsets,
            )
        else:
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

    def retrieve_for_question(
        self,
        question: str,
        source_filename: str | None = None,
    ) -> list[RetrievedPassage]:
        """Retrieve, lexically rerank, and select prompt-ready passages."""
        candidates = retrieve_passages(
            question,
            self._embedder,
            self._store,
            self._config.retrieval_candidate_count,
            source_filename,
        )
        ranked = rerank_passages(question, candidates)
        return select_diverse_passages(ranked, self._config.top_k)

    def build_prompt_with_passages(
        self,
        question: str,
        source_filename: str | None = None,
    ) -> tuple[str, list[RetrievedPassage]]:
        """Return both the generated prompt and the evidence used in it."""
        passages = self.retrieve_for_question(question, source_filename)

        prompt = build_prompt(
            question,
            passages,
            self._config.max_prompt_context_chars,
        )
        return prompt, passages

    def build_prompt_for_question(
        self,
        question: str,
        source_filename: str | None = None,
    ) -> str:
        """Retrieve evidence and return a full prompt, never an LLM answer."""
        prompt, _ = self.build_prompt_with_passages(question, source_filename)
        return prompt

    def status(self) -> int:
        """Return the number of currently indexed chunks."""
        return self._store.count()
