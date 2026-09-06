"""Focused tests for chunk-boundary helpers."""

import pytest

from rag_prompt_builder.chunking import (
    find_preferred_end,
    find_preferred_start,
    normalize_line_endings,
)


def test_normalizes_mixed_line_endings() -> None:
    assert normalize_line_endings("one\r\ntwo\rthree\n") == "one\ntwo\nthree\n"


def test_normalization_is_idempotent() -> None:
    normalized = "one\ntwo\n"
    assert normalize_line_endings(normalized) == normalized


def test_keeps_final_remainder_whole() -> None:
    text = "First paragraph.\n\nShort final paragraph."
    assert find_preferred_end(text, 0, len(text)) == len(text)


def test_prefers_paragraph_over_later_sentence_boundary() -> None:
    text = "First paragraph.\n\nSecond sentence. More unfinished material follows."
    hard_end = text.index(" material")

    assert find_preferred_end(text, 0, hard_end) == text.index("\n\n") + 2


def test_falls_back_to_sentence_boundary() -> None:
    text = "First sentence. Second clause continues beyond the chosen limit."
    hard_end = text.index(" beyond")

    assert find_preferred_end(text, 0, hard_end) == text.index(".") + 1


@pytest.mark.parametrize("punctuation", [";", ";", "·"])
def test_recognizes_greek_sentence_boundaries(punctuation: str) -> None:
    text = f"Γιατί ακυρώθηκε{punctuation} Η εξήγηση συνεχίζεται πιο κάτω."
    hard_end = text.index(" πιο")

    assert find_preferred_end(text, 0, hard_end) == text.index(punctuation) + 1


def test_falls_back_to_hard_boundary() -> None:
    text = "abcdefghijklmnopqrstuvwxyz"
    assert find_preferred_end(text, 0, 10) == 10


def test_respects_nonzero_start_offset() -> None:
    text = "ignored prefix|Useful sentence. More unfinished words here"
    start = text.index("Useful")
    hard_end = text.index(" words")

    assert find_preferred_end(text, start, hard_end) == text.index(".", start) + 1


@pytest.mark.parametrize(
    ("start", "hard_end"),
    [(-1, 2), (2, 2), (3, 2), (0, 4)],
)
def test_rejects_invalid_ranges(start: int, hard_end: int) -> None:
    with pytest.raises(ValueError):
        find_preferred_end("abc", start, hard_end)


def test_next_chunk_prefers_paragraph_start_near_overlap_target() -> None:
    text = "First paragraph continues here.\n\nSecond paragraph starts here."
    second_paragraph = text.index("Second")
    previous_end = len(text)
    overlap = previous_end - (second_paragraph + 4)

    assert find_preferred_start(text, 0, previous_end, overlap) == second_paragraph


def test_next_chunk_prefers_sentence_start_near_overlap_target() -> None:
    text = "First sentence ends. Second sentence contains useful evidence. Tail."
    second_sentence = text.index("Second")
    target = text.index("contains")
    previous_end = len(text)

    assert find_preferred_start(
        text,
        0,
        previous_end,
        previous_end - target,
    ) == second_sentence


def test_next_chunk_falls_back_to_complete_word() -> None:
    text = "alpha beta gamma delta epsilon"
    previous_end = len(text)
    target = text.index("gamma") + 2

    assert find_preferred_start(
        text,
        0,
        previous_end,
        previous_end - target,
    ) == text.index("gamma")


def test_start_alignment_bounds_extra_overlap() -> None:
    text = "first words. " + "middle words " * 20 + "final words."
    previous_end = len(text)
    overlap = 40

    next_start = find_preferred_start(text, 0, previous_end, overlap)
    actual_overlap = previous_end - next_start

    assert overlap // 2 <= actual_overlap <= overlap + overlap // 2


def test_zero_overlap_starts_at_previous_end() -> None:
    assert find_preferred_start("abcdef", 0, 4, 0) == 4
