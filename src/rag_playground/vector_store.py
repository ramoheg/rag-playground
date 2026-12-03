from typing import NamedTuple

import chromadb
from chromadb.api.models.Collection import Collection  # pyright: ignore[reportMissingTypeStubs]
from chromadb.api.types import Metadata, Where

DATABASE_PATH: str = "chroma_data"


class SearchHit(NamedTuple):
    distance: float
    text: str
    metadata: Metadata


def get_collection(name: str) -> Collection:
    client = chromadb.PersistentClient(path=DATABASE_PATH)
    return client.get_or_create_collection(name=name)


def add_chunks(
    collection: Collection,
    chunks: list[str],
    id_prefix: str,
    metadatas: list[Metadata] | None = None,
) -> None:
    if metadatas is not None and len(metadatas) != len(chunks):
        raise ValueError("metadatas must have the same length as chunks.")

    ids: list[str] = [f"{id_prefix}-{index}" for index in range(len(chunks))]
    collection.upsert(ids=ids, documents=chunks, metadatas=metadatas)


def search(
    collection: Collection,
    question: str,
    n_results: int = 3,
    where: Where | None = None,
) -> list[SearchHit]:
    results = collection.query(
        query_texts=[question],
        n_results=n_results,
        where=where,
    )

    documents = results["documents"]
    distances = results["distances"]
    metadatas = results["metadatas"]

    if documents is None or distances is None or metadatas is None:
        raise ValueError("Chroma did not return the expected result fields.")

    return [
        SearchHit(distance=distance, metadata=metadata, text=document)
        for document, distance, metadata in zip(
            documents[0], distances[0], metadatas[0], strict=True
        )
    ]
