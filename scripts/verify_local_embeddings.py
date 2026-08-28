"""Run the real local MiniLM model and report basic embedding properties."""

import math

from rag_prompt_builder.embeddings import ChromaDefaultEmbedder


def cosine_similarity(left: list[float], right: list[float]) -> float:
    dot_product = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    return dot_product / (left_norm * right_norm)


def main() -> None:
    texts = [
        "Why was the project cancelled?",
        "The initiative stopped after its operating budget was withdrawn.",
        "Warm rain is expected near the coast tomorrow.",
    ]

    embedder = ChromaDefaultEmbedder()
    vectors = embedder.embed(texts)
    dimensions = {len(vector) for vector in vectors}

    print(f"Model: {embedder.model_id}")
    print(f"Texts: {len(texts)}")
    print(f"Vectors: {len(vectors)}")
    print(f"Dimensions: {sorted(dimensions)}")
    print(f"Question ↔ cancellation: {cosine_similarity(vectors[0], vectors[1]):.3f}")
    print(f"Question ↔ weather: {cosine_similarity(vectors[0], vectors[2]):.3f}")

    assert len(vectors) == len(texts)
    assert len(dimensions) == 1


if __name__ == "__main__":
    main()
