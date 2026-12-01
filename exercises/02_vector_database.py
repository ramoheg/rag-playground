from typing import NamedTuple

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.api.types import Metadata, Where

DATABASE_PATH: str = "chroma_data"
COLLECTION_NAME: str = "company_knowledge"


class Document(NamedTuple):
    id: str
    topic: str
    text: str


class SearchHit(NamedTuple):
    distance: float
    topic: str
    text: str


DOCUMENTS: list[Document] = [
    Document("hr-1", "hr", "Employees receive 25 days of annual leave per year."),
    Document(
        "hr-2",
        "hr",
        "Holiday requests must be submitted to your manager two weeks in advance.",
    ),
    Document(
        "hr-3",
        "hr",
        "Sick leave must be reported to HR before 9 a.m. on the first day.",
    ),
    Document(
        "it-1",
        "it",
        "Passwords must be changed every 90 days and contain at least 12 characters.",
    ),
    Document("it-2", "it", "Laptops must be locked when you leave your desk."),
    Document(
        "it-3", "it", "New software can be requested through the IT service portal."
    ),
    Document(
        "office-1", "office", "The office is open from 7 a.m. to 7 p.m. on weekdays."
    ),
    Document("office-2", "office", "Meeting rooms can be booked in the calendar app."),
]


def fill_collection(collection: Collection, documents: list[Document]) -> None:
    metadatas: list[Metadata] = [{"topic": doc.topic} for doc in documents]

    collection.upsert(
        ids=[doc.id for doc in documents],
        documents=[doc.text for doc in documents],
        metadatas=metadatas,
    )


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
        SearchHit(distance=distance, topic=str(metadata["topic"]), text=document)
        for document, distance, metadata in zip(
            documents[0], distances[0], metadatas[0], strict=True
        )
    ]


def print_hits(title: str, hits: list[SearchHit]) -> None:
    print(f"\n{title}")

    for hit in hits:
        print(f"{hit.distance:.2f}  [{hit.topic}]  {hit.text}")


def main() -> None:
    client = chromadb.PersistentClient(path=DATABASE_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    fill_collection(collection, DOCUMENTS)
    print(f"Documents in collection: {collection.count()}")

    question: str = "How many vacation days do I get?"

    print_hits(f"'{question}'", search(collection, question))
    print_hits(
        f"'{question}', only IT documents",
        search(collection, question, where={"topic": "it"}),
    )


if __name__ == "__main__":
    main()
