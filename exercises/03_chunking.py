from pathlib import Path

from rag_playground.chunking import chunk_by_paragraph, chunk_by_section, chunk_fixed

HANDBOOK_PATH: Path = Path("exercises/data/handbook.md")


def print_chunks(title: str, chunks: list[str]) -> None:
    print(f"\n===== {title}: {len(chunks)} chunks =====")

    for index, chunk in enumerate(chunks, start=1):
        print(f"\n--- Chunk {index} ---\n{chunk}")


def main() -> None:
    text: str = HANDBOOK_PATH.read_text(encoding="utf-8")

    print_chunks("Fixed size", chunk_fixed(text, size=300, overlap=50))
    print_chunks("By paragraph", chunk_by_paragraph(text))
    print_chunks("By section", chunk_by_section(text))


if __name__ == "__main__":
    main()
