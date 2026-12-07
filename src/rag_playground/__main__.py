import argparse
import os
from pathlib import Path

from anthropic import Anthropic
from dotenv import find_dotenv, load_dotenv

from rag_playground.answer import answer_question
from rag_playground.ingest import ingest_file
from rag_playground.vector_store import get_collection

COLLECTION_NAME: str = "documents"
DOCUMENT_EXTENSIONS: set[str] = {".md", ".txt"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask questions about your documents.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser(
        "ingest", help="load documents into the database"
    )
    ingest_parser.add_argument("path", type=Path, help="a file or folder to ingest")

    ask_parser = subparsers.add_parser("ask", help="ask a question about the documents")
    ask_parser.add_argument("question", help="the question to ask")

    return parser.parse_args()


def create_client() -> Anthropic:
    load_dotenv(find_dotenv(usecwd=True))

    if not os.getenv("ANTHROPIC_API_KEY"):
        raise SystemExit(
            "This command needs an Anthropic API key. "
            "Set ANTHROPIC_API_KEY or add it to a .env file."
        )

    return Anthropic()


def find_documents(folder: Path) -> list[Path]:
    return sorted(
        file
        for file in folder.iterdir()
        if file.is_file() and file.suffix.lower() in DOCUMENT_EXTENSIONS
    )


def run_ingest(path: Path) -> None:
    if not path.exists():
        raise SystemExit(f"Error: '{path}' does not exist.")

    files: list[Path] = find_documents(path) if path.is_dir() else [path]

    if not files:
        extensions: str = ", ".join(sorted(DOCUMENT_EXTENSIONS))
        raise SystemExit(f"No documents ({extensions}) found in '{path}'.")

    collection = get_collection(COLLECTION_NAME)

    for file in files:
        chunks: int = ingest_file(collection, file)
        print(f"Ingested {file.name} ({chunks} chunks)")


def run_ask(question: str) -> None:
    collection = get_collection(COLLECTION_NAME)

    if collection.count() == 0:
        raise SystemExit(
            "No documents found. Run 'rag-playground ingest <path>' first."
        )

    client: Anthropic = create_client()
    result = answer_question(client, collection, question)

    print(f"\nQuestion: {question}\n")

    if not result.found:
        print("No answer found in the documents.")
        print(result.answer)
        return

    print(result.answer)
    print(f"\nSources: {', '.join(result.sources)}")


def main() -> None:
    args = parse_args()

    match args.command:
        case "ingest":
            run_ingest(args.path)
        case "ask":
            run_ask(args.question)
        case _:
            raise SystemExit(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
