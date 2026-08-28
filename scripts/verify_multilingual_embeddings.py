"""Verify Greek and cross-language similarity with the real local model."""

import math

from rag_prompt_builder.embeddings import MultilingualSentenceTransformerEmbedder


def cosine_similarity(left: list[float], right: list[float]) -> float:
    dot_product = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    return dot_product / (left_norm * right_norm)


def main() -> None:
    texts = [
        "Γιατί ακυρώθηκε το έργο;",
        "Το έργο σταμάτησε επειδή δεν υπήρχε αρκετή χρηματοδότηση.",
        "Αύριο αναμένεται ηλιοφάνεια και ασθενείς άνεμοι.",
        "Why was the project cancelled?",
    ]

    embedder = MultilingualSentenceTransformerEmbedder()
    vectors = embedder.embed(texts)
    dimensions = {len(vector) for vector in vectors}

    greek_relevant = cosine_similarity(vectors[0], vectors[1])
    greek_unrelated = cosine_similarity(vectors[0], vectors[2])
    cross_language = cosine_similarity(vectors[3], vectors[1])

    print(f"Model: {embedder.model_id}")
    print(f"Texts: {len(texts)}")
    print(f"Vectors: {len(vectors)}")
    print(f"Dimensions: {sorted(dimensions)}")
    print(f"Greek question ↔ Greek evidence: {greek_relevant:.3f}")
    print(f"Greek question ↔ Greek weather: {greek_unrelated:.3f}")
    print(f"English question ↔ Greek evidence: {cross_language:.3f}")

    assert len(vectors) == len(texts)
    assert len(dimensions) == 1
    assert greek_relevant > greek_unrelated
    assert cross_language > greek_unrelated


if __name__ == "__main__":
    main()
