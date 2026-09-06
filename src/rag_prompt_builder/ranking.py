"""Lightweight lexical reranking for semantic retrieval candidates."""

from collections import Counter
from collections.abc import Sequence
import math
import re

from rag_prompt_builder.models import RetrievedPassage


_TOKEN = re.compile(r"[^\W_]+", flags=re.UNICODE)
_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "did",
    "do",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
    "από",
    "για",
    "γιατί",
    "είναι",
    "ήταν",
    "η",
    "και",
    "με",
    "ο",
    "σε",
    "της",
    "τι",
    "το",
    "του",
}
_GENERIC_FILENAME_WORDS = {
    "document",
    "greek",
    "history",
    "long",
    "manual",
    "project",
    "report",
    "text",
    "txt",
}


def tokenize(text: str) -> list[str]:
    """Return normalized content words for language-neutral lexical matching."""
    return [
        token
        for token in (match.group(0).casefold() for match in _TOKEN.finditer(text))
        if len(token) > 1 and token not in _STOP_WORDS
    ]


def lexical_scores(
    question: str,
    passages: Sequence[RetrievedPassage],
) -> list[float]:
    """Calculate BM25 scores over the retrieved candidate pool."""
    items = list(passages)
    query_terms = set(tokenize(question))

    if not items or not query_terms:
        return [0.0] * len(items)

    documents = []
    for passage in items:
        # Filenames frequently contain stable product or project identifiers.
        # Give those identifiers extra weight without requiring schema-specific
        # metadata or automatic entity extraction in the MVP.
        filename = f"{passage.source_filename} " * 4
        documents.append(tokenize(f"{filename}{passage.text}"))
    term_counts = [Counter(document) for document in documents]
    average_length = sum(map(len, documents)) / len(documents)

    document_frequencies = {
        term: sum(term in counts for counts in term_counts)
        for term in query_terms
    }
    document_count = len(documents)
    k1 = 1.5
    length_normalization = 0.75
    scores = []

    for passage, document, counts in zip(items, documents, term_counts):
        score = 0.0
        document_length = len(document)

        for term in query_terms:
            frequency = counts[term]
            if frequency == 0:
                continue

            containing_documents = document_frequencies[term]
            inverse_document_frequency = math.log(
                1
                + (
                    document_count
                    - containing_documents
                    + 0.5
                )
                / (containing_documents + 0.5)
            )
            denominator = frequency + k1 * (
                1
                - length_normalization
                + length_normalization
                * document_length
                / max(average_length, 1.0)
            )
            score += inverse_document_frequency * (
                frequency * (k1 + 1) / denominator
            )

        filename_identifiers = (
            set(tokenize(passage.source_filename))
            - _GENERIC_FILENAME_WORDS
        )
        score += 10.0 * len(query_terms & filename_identifiers)

        scores.append(score)

    return scores


def rerank_passages(
    question: str,
    passages: Sequence[RetrievedPassage],
) -> list[RetrievedPassage]:
    """Fuse semantic order with lexical BM25 order using weighted RRF."""
    items = list(passages)
    scores = lexical_scores(question, items)

    if not any(score > 0 for score in scores):
        return items

    lexical_order = sorted(
        (index for index, score in enumerate(scores) if score > 0),
        key=lambda index: (-scores[index], index),
    )
    lexical_ranks = {
        index: rank
        for rank, index in enumerate(lexical_order, start=1)
    }
    rrf_constant = 60

    def combined_score(index: int) -> float:
        semantic_score = 1.0 / (rrf_constant + index + 1)
        lexical_rank = lexical_ranks.get(index)

        if lexical_rank is None:
            return semantic_score

        lexical_score = 1.5 / (rrf_constant + lexical_rank)
        return semantic_score + lexical_score

    ranked_indices = sorted(
        range(len(items)),
        key=lambda index: (-combined_score(index), index),
    )
    return [items[index] for index in ranked_indices]


def passage_overlap_fraction(
    left: RetrievedPassage,
    right: RetrievedPassage,
) -> float:
    """Return how much of the shorter passage overlaps in source coordinates."""
    if left.source_path != right.source_path:
        return 0.0

    overlap_start = max(left.start_char, right.start_char)
    overlap_end = min(left.end_char, right.end_char)
    overlap_chars = max(0, overlap_end - overlap_start)
    shorter_length = min(
        left.end_char - left.start_char,
        right.end_char - right.start_char,
    )

    if shorter_length <= 0:
        return 0.0

    return overlap_chars / shorter_length


def select_diverse_passages(
    passages: Sequence[RetrievedPassage],
    limit: int,
    max_overlap_fraction: float = 0.5,
) -> list[RetrievedPassage]:
    """Select ranked passages without spending prompt slots on near-duplicates."""
    if limit <= 0:
        raise ValueError("limit must be greater than zero")

    if not 0 <= max_overlap_fraction <= 1:
        raise ValueError("max_overlap_fraction must be between zero and one")

    selected: list[RetrievedPassage] = []

    for candidate in passages:
        is_too_redundant = any(
            passage_overlap_fraction(candidate, existing)
            >= max_overlap_fraction
            for existing in selected
        )

        if not is_too_redundant:
            selected.append(candidate)

        if len(selected) == limit:
            break

    return selected
