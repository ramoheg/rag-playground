from collections.abc import Callable
from pathlib import Path

from chromadb.api.models.Collection import Collection  # pyright: ignore[reportMissingTypeStubs]

from rag_playground.chunking import chunk_by_paragraph, chunk_by_section, chunk_fixed
from rag_playground.vector_store import SearchHit, add_chunks, get_collection, search

HANDBOOK_PATH: Path = Path("exercises/data/handbook.md")

STRATEGIES: dict[str, Callable[[str], list[str]]] = {
    "fixed": lambda text: chunk_fixed(text, size=300, overlap=50),
    "paragraph": chunk_by_paragraph,
    "section": chunk_by_section,
}

QUESTIONS: list[str] = [
    "How many vacation days do I get if I'm 55?",
    "When do I need a doctor's note?",
    "Can I get a monitor for home?",
]


def main() -> None:
    text: str = HANDBOOK_PATH.read_text(encoding="utf-8")
    collections: dict[str, Collection] = {}

    for name, chunk_function in STRATEGIES.items():
        chunks: list[str] = chunk_function(text)
        collection: Collection = get_collection(f"handbook_{name}")
        add_chunks(collection, chunks, id_prefix=name)

        collections[name] = collection
        print(f"{name}: {len(chunks)} chunks")

    for question in QUESTIONS:
        print(f"\n=== {question} ===")

        for name, collection in collections.items():
            hit: SearchHit = search(collection, question, n_results=1)[0]
            print(f"\n[{name}] {hit.distance:.2f}\n{hit.text}")


if __name__ == "__main__":
    main()
