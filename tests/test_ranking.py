"""Tests for lexical scoring and semantic/lexical rank fusion."""

import pytest

from rag_prompt_builder.models import RetrievedPassage
from rag_prompt_builder.ranking import (
    lexical_scores,
    passage_overlap_fraction,
    rerank_passages,
    select_diverse_passages,
    tokenize,
)


def passage(
    chunk_id: str,
    text: str,
    distance: float,
    filename: str = "manual.txt",
) -> RetrievedPassage:
    return RetrievedPassage(
        chunk_id,
        text,
        f"/documents/{filename}",
        filename,
        0,
        0,
        len(text),
        distance,
    )


def test_tokenize_is_unicode_aware_and_removes_common_stop_words() -> None:
    assert tokenize("Why was το Έργο Αιγίς cancelled?") == [
        "έργο",
        "αιγίσ",
        "cancelled",
    ]


def test_lexical_scores_reward_exact_technical_terms() -> None:
    passages = [
        passage("generic", "The project had a successful pilot.", 0.1),
        passage("exact", "East Harbor Library remained in service.", 0.2),
    ]

    scores = lexical_scores("East Harbor Library outcome", passages)

    assert scores[1] > scores[0]


def test_lexical_scores_treat_filename_identifiers_as_strong_metadata() -> None:
    passages = [
        passage(
            "generic",
            "Funding problems cancelled a project.",
            0.1,
            "project_history.txt",
        ),
        passage(
            "named",
            "Η χρηματοδότηση δεν ανανεώθηκε.",
            0.2,
            "project_aegis_greek.txt",
        ),
    ]

    scores = lexical_scores(
        "What funding problems cancelled Project Aegis?",
        passages,
    )

    assert scores[1] > scores[0]


def test_lexical_evidence_can_outrank_a_semantic_distractor() -> None:
    semantic_distractor = passage(
        "distractor",
        "An unrelated project was cancelled after technical problems.",
        0.1,
    )
    named_evidence = passage(
        "evidence",
        "The East Harbor Library pilot remained in service.",
        0.2,
    )

    ranked = rerank_passages(
        "Did the East Harbor Library pilot fail technically?",
        [semantic_distractor, named_evidence],
    )

    assert [item.chunk_id for item in ranked] == ["evidence", "distractor"]


def test_no_lexical_overlap_preserves_semantic_order() -> None:
    passages = [
        passage("first", "alpha", 0.1),
        passage("second", "beta", 0.2),
    ]

    assert rerank_passages("unmatched terminology", passages) == passages


def test_passage_overlap_fraction_uses_source_coordinates() -> None:
    left = RetrievedPassage(
        "left", "a" * 100, "/documents/a.txt", "a.txt", 0, 0, 100, 0.1
    )
    right = RetrievedPassage(
        "right", "b" * 100, "/documents/a.txt", "a.txt", 1, 50, 150, 0.2
    )

    assert passage_overlap_fraction(left, right) == 0.5


def test_diverse_selection_skips_heavily_overlapping_passages() -> None:
    first = RetrievedPassage(
        "first", "a" * 100, "/documents/a.txt", "a.txt", 0, 0, 100, 0.1
    )
    duplicate = RetrievedPassage(
        "duplicate", "b" * 100, "/documents/a.txt", "a.txt", 1, 40, 140, 0.2
    )
    useful = RetrievedPassage(
        "useful", "c" * 100, "/documents/a.txt", "a.txt", 2, 140, 240, 0.3
    )

    selected = select_diverse_passages([first, duplicate, useful], limit=2)

    assert [item.chunk_id for item in selected] == ["first", "useful"]


@pytest.mark.parametrize(
    ("limit", "max_overlap_fraction"),
    [(0, 0.5), (1, -0.1), (1, 1.1)],
)
def test_diverse_selection_rejects_invalid_settings(
    limit: int,
    max_overlap_fraction: float,
) -> None:
    with pytest.raises(ValueError):
        select_diverse_passages([], limit, max_overlap_fraction)
