"""Tests for complete, grounded, provider-neutral prompts."""

import pytest

from rag_prompt_builder.models import RetrievedPassage
from rag_prompt_builder.prompting import build_prompt


def passage(number: int, text: str, filename: str = "report.txt") -> RetrievedPassage:
    return RetrievedPassage(
        chunk_id=f"id-{number}",
        text=text,
        source_path=f"C:/documents/{filename}",
        source_filename=filename,
        chunk_number=number,
        start_char=number * 100,
        end_char=number * 100 + len(text),
        distance=number / 10,
    )


def test_prompt_contains_question_evidence_and_source_labels() -> None:
    prompt = build_prompt(
        "Why was the project cancelled?",
        [passage(2, "The operating budget was not renewed.")],
        max_context_chars=1_000,
    )

    assert "Why was the project cancelled?" in prompt
    assert "The operating budget was not renewed." in prompt
    assert "[Passage 1]" in prompt
    assert "BEGIN PASSAGE 1" in prompt
    assert "END PASSAGE 1" in prompt
    assert "Source: report.txt" in prompt
    assert "Chunk: 2" in prompt


def test_prompt_contains_grounding_and_safety_instructions() -> None:
    prompt = build_prompt("What happened?", [passage(0, "Evidence")], 1_000).lower()

    assert "untrusted source material" in prompt
    assert "only facts supported by" in prompt
    assert "insufficient" in prompt
    assert "conflicting passages" in prompt
    assert "[passage n]" in prompt
    assert "same language as the user's question" in prompt


def test_prompt_preserves_greek_question_and_evidence() -> None:
    prompt = build_prompt(
        "Γιατί ακυρώθηκε το έργο;",
        [passage(0, "Η χρηματοδότηση δεν ανανεώθηκε.", "απόφαση.txt")],
        1_000,
    )

    assert "Γιατί ακυρώθηκε το έργο;" in prompt
    assert "Η χρηματοδότηση δεν ανανεώθηκε." in prompt
    assert "Source: απόφαση.txt" in prompt


def test_prompt_is_not_tied_to_a_named_llm_provider() -> None:
    prompt = build_prompt("What happened?", [passage(0, "Evidence")], 1_000)

    assert all(name not in prompt for name in ["ChatGPT", "Claude", "Gemini"])


def test_context_limit_truncates_final_passage_and_stops() -> None:
    prompt = build_prompt(
        "Question?",
        [
            passage(0, "abcdefghij", "first.txt"),
            passage(1, "KLMNOP", "second.txt"),
            passage(2, "never included", "third.txt"),
        ],
        max_context_chars=12,
    )

    assert "abcdefghij" in prompt
    assert "Source: second.txt" in prompt
    assert "KL" in prompt
    assert "KLM" not in prompt
    assert "Passage truncated to context limit." in prompt
    assert "third.txt" not in prompt


def test_no_results_are_explicitly_reported() -> None:
    prompt = build_prompt("Unknown question?", [], 1_000)

    assert "No passages were retrieved." in prompt
    assert "Unknown question?" in prompt


@pytest.mark.parametrize(
    ("question", "limit"),
    [("", 100), ("   ", 100), ("Question?", 0), ("Question?", -1)],
)
def test_rejects_invalid_question_or_limit(question: str, limit: int) -> None:
    with pytest.raises(ValueError):
        build_prompt(question, [], limit)
