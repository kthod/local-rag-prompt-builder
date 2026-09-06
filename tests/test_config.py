"""Focused tests for application configuration."""

from pathlib import Path

import pytest

from rag_prompt_builder.config import AppConfig


def test_default_config_is_valid() -> None:
    config = AppConfig()

    assert config.database_path == Path(".rag-data/chroma")
    assert config.collection_name == "rag_documents_bge_m3"
    assert config.chunk_overlap < config.chunk_size
    assert config.max_chunk_tokens == 512
    assert config.chunk_overlap_tokens == 64
    assert config.retrieval_candidate_count == 50
    assert config.top_k == 10


@pytest.mark.parametrize(
    "overrides",
    [
        {"collection_name": "   "},
        {"chunk_size": 0},
        {"chunk_overlap": -1},
        {"max_chunk_tokens": 0},
        {"chunk_overlap_tokens": -1},
        {"embedding_batch_size": 0},
        {"retrieval_candidate_count": 0},
        {"top_k": 0},
        {"max_prompt_context_chars": 0},
    ],
)
def test_config_rejects_invalid_individual_values(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        AppConfig(**overrides)  # type: ignore[arg-type]


@pytest.mark.parametrize("overlap", [1_200, 1_201])
def test_config_rejects_overlap_that_does_not_move_forward(overlap: int) -> None:
    with pytest.raises(ValueError):
        AppConfig(chunk_size=1_200, chunk_overlap=overlap)


@pytest.mark.parametrize("overlap", [120, 121])
def test_config_rejects_token_overlap_that_does_not_move_forward(
    overlap: int,
) -> None:
    with pytest.raises(ValueError):
        AppConfig(max_chunk_tokens=120, chunk_overlap_tokens=overlap)


def test_config_rejects_more_prompt_passages_than_candidates() -> None:
    with pytest.raises(ValueError):
        AppConfig(retrieval_candidate_count=4, top_k=5)
