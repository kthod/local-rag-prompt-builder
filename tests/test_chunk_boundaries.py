"""Focused tests for chunk-boundary helpers."""

import pytest

from rag_prompt_builder.chunking import find_preferred_end, normalize_line_endings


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
