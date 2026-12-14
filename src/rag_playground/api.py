import os
from functools import lru_cache
from typing import Annotated

from anthropic import Anthropic
from chromadb import Collection
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel

from rag_playground.answer import RagAnswer, answer_question
from rag_playground.vector_store import COLLECTION_NAME, get_collection

app = FastAPI(title="RAG Playground")


class AskRequest(BaseModel):
    question: str


@lru_cache
def get_client() -> Anthropic:
    load_dotenv()

    if not os.getenv("ANTHROPIC_API_KEY"):
        raise HTTPException(status_code=503, detail="No Anthropic API Key found.")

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
