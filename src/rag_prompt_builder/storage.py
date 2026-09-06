"""Persistent local Chroma storage with embedding-model safeguards."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import chromadb

from rag_prompt_builder.models import Chunk, RetrievedPassage


EMBEDDING_MODEL_METADATA_KEY = "embedding_model_id"


class EmbeddingModelMismatchError(ValueError):
    """Raised when a collection uses a different embedding space."""


class ChromaStore:
    """Own a persistent Chroma collection for precomputed embeddings."""

    def __init__(
        self,
        database_path: str | Path,
        collection_name: str,
        embedding_model_id: str,
        client: Any | None = None,
    ) -> None:
        resolved_database_path = Path(database_path).resolve()
        if not collection_name.strip():
            raise ValueError("collection_name must not be blank")

        if not embedding_model_id.strip():
            raise ValueError("embedding_model_id must not be blank")

        if client is None:
            client = chromadb.PersistentClient(
                path=str(resolved_database_path)
            )

        collection = client.get_or_create_collection(
            name=collection_name,
            metadata={
                EMBEDDING_MODEL_METADATA_KEY: embedding_model_id,
            },
            configuration={
                "hnsw": {
                    "space": "cosine",
                }
            },
            embedding_function=None,
        )

        collection_metadata = collection.metadata or {}
        stored_model_id = collection_metadata.get(
            EMBEDDING_MODEL_METADATA_KEY
        )

        if stored_model_id != embedding_model_id:
            raise EmbeddingModelMismatchError(
                "Collection embedding model mismatch: "
                f"expected {embedding_model_id!r}, "
                f"found {stored_model_id!r}"
            )

        self._database_path = resolved_database_path
        self._client = client
        self._collection = collection
        self._embedding_model_id = embedding_model_id

    @property
    def embedding_model_id(self) -> str:
        """Return the embedding identity accepted by this store."""
        return self._embedding_model_id

    def count(self) -> int:
        """Return the number of stored chunks in the collection."""
        return int(self._collection.count())

    def replace_source(
        self,
        source_path: str | Path,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
        batch_size: int,
    ) -> int:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")

        resolved_source = str(Path(source_path).resolve())

        chunk_items = list(chunks)
        vector_items = list(embeddings)

        if len(chunk_items) != len(vector_items):
            raise ValueError(
                "chunks and embeddings must contain the same number of items"
            )

        if any(chunk.source_path != resolved_source for chunk in chunk_items):
            raise ValueError("All chunks must belong to the same source")

        chunk_ids = [chunk.chunk_id for chunk in chunk_items]

        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("Chunk IDs must be unique")

        plain_vectors = [list(vector) for vector in vector_items]

        if plain_vectors:
            expected_dimension = len(plain_vectors[0])

            if expected_dimension == 0:
                raise ValueError(
                    "Embedding vectors must have a non-zero dimension"
                )

            if any(
                len(vector) != expected_dimension
                for vector in plain_vectors
            ):
                raise ValueError(
                    "All embedding vectors must have the same dimension"
                )

        # Everything above this point is validation. Do not move deletion earlier.
        self._collection.delete(
            where={
                "source_path": resolved_source,
            }
        )

        for batch_start in range(0, len(chunk_items), batch_size):
            batch_end = batch_start + batch_size

            batch_chunks = chunk_items[batch_start:batch_end]
            batch_vectors = plain_vectors[batch_start:batch_end]

            self._collection.upsert(
                ids=[
                    chunk.chunk_id
                    for chunk in batch_chunks
                ],
                documents=[
                    chunk.text
                    for chunk in batch_chunks
                ],
                embeddings=[
                    list(vector)
                    for vector in batch_vectors
                ],
                metadatas=[
                    {
                        "source_path": chunk.source_path,
                        "source_filename": chunk.source_filename,
                        "chunk_number": chunk.chunk_number,
                        "start_char": chunk.start_char,
                        "end_char": chunk.end_char,
                    }
                    for chunk in batch_chunks
                ],
            )

        return len(chunk_items)

    def query(
        self,
        query_embedding: Sequence[float],
        top_k: int,
        source_filename: str | None = None,
    ) -> list[RetrievedPassage]:
        """Return the closest passages for one precomputed query vector."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        if source_filename is not None and not source_filename.strip():
            raise ValueError("source_filename must not be blank")

        plain_vector = [
            float(value)
            for value in query_embedding
        ]

        if not plain_vector:
            raise ValueError("query_embedding must not be empty")

        stored_count = self.count()

        if stored_count == 0:
            return []

        n_results = min(top_k, stored_count)

        query_arguments: dict[str, Any] = {
            "query_embeddings": [plain_vector],
            "n_results": n_results,
            "include": [
                "documents",
                "metadatas",
                "distances",
            ],
        }

        if source_filename is not None:
            query_arguments["where"] = {
                "source_filename": source_filename,
            }

        result = self._collection.query(**query_arguments)

        ids = result["ids"][0]
        documents = result["documents"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]

        passages = []

        for chunk_id, document, metadata, distance in zip(
            ids,
            documents,
            metadatas,
            distances,
        ):
            passages.append(
                RetrievedPassage(
                    chunk_id=chunk_id,
                    text=document,
                    source_path=str(metadata["source_path"]),
                    source_filename=str(metadata["source_filename"]),
                    chunk_number=int(metadata["chunk_number"]),
                    start_char=int(metadata["start_char"]),
                    end_char=int(metadata["end_char"]),
                    distance=float(distance),
                )
            )

        return passages
