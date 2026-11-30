import math

from chromadb.utils import embedding_functions

SENTENCES: list[str] = [
    # time off: same topic, different words
    "Employees receive 25 days of annual leave per year.",
    "Holiday requests must be submitted to your manager two weeks in advance.",
    # Python: a different topic that belongs together
    "Python uses indentation instead of curly braces to define code blocks.",
    "A list comprehension creates a new list from an existing one in a single line.",
    # unrelated
    "The cat sleeps on the sofa all afternoon.",
    # a trap: shares a word with the question, but has a different meaning
    "The vacation rental near the beach has three bedrooms.",
]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot_product: float = sum(x * y for x, y in zip(a, b, strict=True))
    norms: float = math.sqrt(sum(x**2 for x in a) * sum(y**2 for y in b))

    return dot_product / norms


def rank_sentences(question: str, sentences: list[str]) -> list[tuple[float, str]]:
    embed = embedding_functions.DefaultEmbeddingFunction()

    question_vector: list[float] = embed([question])[0].tolist()
    sentence_vectors: list[list[float]] = [v.tolist() for v in embed(sentences)]

    scores: list[tuple[float, str]] = [
        (cosine_similarity(question_vector, vector), sentence)
        for sentence, vector in zip(sentences, sentence_vectors, strict=True)
    ]

    return sorted(scores, reverse=True)


def main() -> None:
    question: str = "How much time off can I take?"
    print(f"Question: {question}\n")

    for score, sentence in rank_sentences(question, SENTENCES):
        print(f"{score:.2f}  {sentence}")


if __name__ == "__main__":
    main()
