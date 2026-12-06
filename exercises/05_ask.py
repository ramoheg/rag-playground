from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

from rag_playground.answer import answer_question
from rag_playground.ingest import ingest_file
from rag_playground.vector_store import get_collection

HANDBOOK_PATH: Path = Path("exercises/data/handbook.md")

QUESTIONS: list[str] = [
    "When do I need a doctor's note?",
    "When is the Christmas party?",
]


def main() -> None:
    load_dotenv()
    client = Anthropic()

    collection = get_collection("handbook")
    ingest_file(collection, HANDBOOK_PATH)

    for question in QUESTIONS:
        result = answer_question(client, collection, question)

        print(f"\nQuestion: {question}")
        print(f"Found:    {result.found}")
        print(f"Answer:   {result.answer}")
        print(f"Sources:  {', '.join(result.sources)}")


if __name__ == "__main__":
    main()
