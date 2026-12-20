import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from anthropic import Anthropic
from chromadb import Collection
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, UploadFile
from pydantic import BaseModel

from rag_playground.answer import RagAnswer, answer_question
from rag_playground.ingest import DOCUMENT_EXTENSIONS, ingest_text
from rag_playground.vector_store import COLLECTION_NAME, get_collection

app = FastAPI(title="RAG Playground")


class AskRequest(BaseModel):
    question: str


class IngestResponse(BaseModel):
    source: str
    chunks: int


@lru_cache
def get_client() -> Anthropic:
    load_dotenv()

    if not os.getenv("ANTHROPIC_API_KEY"):
        raise HTTPException(status_code=503, detail="No Anthropic API key found.")

    return Anthropic()


@lru_cache
def get_documents_collection() -> Collection:
    return get_collection(COLLECTION_NAME)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask")
def ask(
    request: AskRequest,
    client: Annotated[Anthropic, Depends(get_client)],
    collection: Annotated[Collection, Depends(get_documents_collection)],
) -> RagAnswer:
    if collection.count() == 0:
        raise HTTPException(
            status_code=503, detail="No documents have been ingested yet."
        )

    return answer_question(client, collection, request.question)


@app.post("/ingest")
def ingest(
    file: UploadFile,
    collection: Annotated[Collection, Depends(get_documents_collection)],
) -> IngestResponse:
    upload_path: Path = Path(file.filename or "upload.txt")
    source_name: str = upload_path.name

    if upload_path.suffix.lower() not in DOCUMENT_EXTENSIONS:
        raise HTTPException(
            status_code=400, detail=f"Unsupported file type: {upload_path.suffix}"
        )

    try:
        text: str = file.file.read().decode(encoding="utf-8")
    except UnicodeDecodeError as e:
        raise HTTPException(
            status_code=400, detail="The file is not valid UTF-8 text."
        ) from e

    if not text.strip():
        raise HTTPException(status_code=400, detail="The file is empty.")

    chunk_count: int = ingest_text(collection, text, source_name)

    if chunk_count == 0:
        raise HTTPException(
            status_code=400, detail="The file contains no text to ingest."
        )

    return IngestResponse(source=source_name, chunks=chunk_count)
