from pathlib import Path

from chromadb import Collection
from chromadb.api.types import Metadata

from rag_playground.chunking import chunk_by_section, is_heading
from rag_playground.vector_store import add_chunks

DOCUMENT_EXTENSIONS: set[str] = {".md", ".txt"}


def get_section(chunk: str) -> str:
    first_line: str = chunk.splitlines()[0]
    return first_line.lstrip("# ") if is_heading(first_line) else "Introduction"


def ingest_text(collection: Collection, text: str, source_name: str) -> int:
    chunks: list[str] = chunk_by_section(text)

    if not chunks:
        return 0

    metadatas: list[Metadata] = [
        {"source": source_name, "section": get_section(chunk)} for chunk in chunks
    ]

    add_chunks(
        collection, chunks, id_prefix=Path(source_name).stem, metadatas=metadatas
    )

    return len(chunks)


def ingest_file(collection: Collection, path: Path) -> int:
    text: str = path.read_text(encoding="utf-8")

    return ingest_text(collection, text, source_name=path.name)
