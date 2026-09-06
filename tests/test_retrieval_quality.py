"""Opt-in semantic retrieval evaluation using the real multilingual model.

Run with::

    RUN_MODEL_EVALS=1 pytest tests/test_retrieval_quality.py -q -s

The first run downloads the sentence-transformers model. Later runs are local.
These tests intentionally use realistic distractor documents rather than mocked
vectors, so they are kept out of the default fast test suite.
"""

from dataclasses import dataclass
import os
from pathlib import Path

import pytest

from rag_prompt_builder.config import AppConfig
from rag_prompt_builder.embeddings import BgeM3Embedder
from rag_prompt_builder.models import RetrievedPassage
from rag_prompt_builder.pipeline import RagPipeline
from rag_prompt_builder.storage import ChromaStore


pytestmark = [
    pytest.mark.model_eval,
    pytest.mark.skipif(
        os.environ.get("RUN_MODEL_EVALS") != "1",
        reason="set RUN_MODEL_EVALS=1 to run real-model retrieval evaluations",
    ),
]

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True, slots=True)
class RetrievalCase:
    name: str
    question: str
    expected_source: str
    evidence_terms: tuple[str, ...]


CASES = (
    RetrievalCase(
        name="northstar cancellation",
        question="Why was Project Northstar cancelled?",
        expected_source="project_history.txt",
        evidence_terms=("operating budget was not renewed",),
    ),
    RetrievalCase(
        name="helios cancellation with distractors",
        question="What were the actual reasons Project Helios was cancelled?",
        expected_source="project_helios_long.txt",
        evidence_terms=("4.2 million funding gap", "fourteen-month delay"),
    ),
    RetrievalCase(
        name="aegis cancellation in Greek",
        question="Γιατί ακυρώθηκε η πλήρης ανάπτυξη του Έργου Αιγίς;",
        expected_source="project_aegis_greek.txt",
        evidence_terms=("χρηματοδοτικό κενό των 780.000 ευρώ",),
    ),
    RetrievalCase(
        name="cross-language English query over Greek evidence",
        question="What funding and certification problems cancelled Project Aegis?",
        expected_source="project_aegis_greek.txt",
        evidence_terms=("χρηματοδοτικό κενό των 780.000 ευρώ",),
    ),
    RetrievalCase(
        name="helios pilot outcome",
        question="Did the East Harbor Library pilot fail technically?",
        expected_source="project_helios_long.txt",
        evidence_terms=("successful library pilot", "more than six hours"),
    ),
)


@pytest.fixture(scope="module")
def indexed_pipeline(
    tmp_path_factory: pytest.TempPathFactory,
) -> RagPipeline:
    database_path = tmp_path_factory.mktemp("retrieval-eval") / "chroma"
    config = AppConfig(database_path=database_path)
    embedder = BgeM3Embedder()
    store = ChromaStore(
        config.database_path,
        config.collection_name,
        embedder.model_id,
    )
    pipeline = RagPipeline(config, embedder, store)

    for filename in (
        "project_history.txt",
        "project_helios_long.txt",
        "project_aegis_greek.txt",
    ):
        assert pipeline.index_file(PROJECT_ROOT / "examples" / filename) > 0

    return pipeline


def _rank_of_source(passages: list[RetrievedPassage], filename: str) -> int | None:
    return next(
        (
            rank
            for rank, passage in enumerate(passages, start=1)
            if passage.source_filename == filename
        ),
        None,
    )


def _format_results(passages: list[RetrievedPassage]) -> str:
    return "\n".join(
        f"{rank}. {passage.source_filename} chunk={passage.chunk_number} "
        f"distance={passage.distance:.4f} text={passage.text[:100]!r}"
        for rank, passage in enumerate(passages, start=1)
    )


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_retrieves_expected_source_and_evidence(
    case: RetrievalCase,
    indexed_pipeline: RagPipeline,
) -> None:
    passages = indexed_pipeline.retrieve_for_question(case.question)
    diagnostic = f"Query: {case.question}\n{_format_results(passages)}"
    print(f"\n{diagnostic}")
    source_rank = _rank_of_source(passages, case.expected_source)

    assert source_rank is not None and source_rank <= 3, diagnostic
    assert any(
        term.casefold() in passage.text.casefold()
        for term in case.evidence_terms
        for passage in passages
        if passage.source_filename == case.expected_source
    ), diagnostic


def test_retrieval_suite_mean_reciprocal_rank(
    indexed_pipeline: RagPipeline,
) -> None:
    """Catch broad ranking regressions while allowing one difficult query."""
    reciprocal_ranks = []

    for case in CASES:
        passages = indexed_pipeline.retrieve_for_question(case.question)
        rank = _rank_of_source(passages, case.expected_source)
        reciprocal_ranks.append(0.0 if rank is None else 1.0 / rank)

    mean_reciprocal_rank = sum(reciprocal_ranks) / len(reciprocal_ranks)
    print(f"\nSource MRR: {mean_reciprocal_rank:.3f}")
    assert mean_reciprocal_rank >= 0.8, reciprocal_ranks
