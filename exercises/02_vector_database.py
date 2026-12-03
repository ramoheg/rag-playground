from typing import NamedTuple

from chromadb.api.types import Metadata

from rag_playground.vector_store import SearchHit, add_chunks, get_collection, search

COLLECTION_NAME: str = "company_knowledge"


class Document(NamedTuple):
    topic: str
    text: str


DOCUMENTS: list[Document] = [
    Document("hr", "Employees receive 25 days of annual leave per year."),
    Document(
        "hr", "Holiday requests must be submitted to your manager two weeks in advance."
    ),
    Document("hr", "Sick leave must be reported to HR before 9 a.m. on the first day."),
    Document(
        "it",
        "Passwords must be changed every 90 days and contain at least 12 characters.",
    ),
    Document("it", "Laptops must be locked when you leave your desk."),
    Document("it", "New software can be requested through the IT service portal."),
    Document("office", "The office is open from 7 a.m. to 7 p.m. on weekdays."),
    Document("office", "Meeting rooms can be booked in the calendar app."),
]


def print_hits(title: str, hits: list[SearchHit]) -> None:
    print(f"\n{title}")

    for hit in hits:
        topic = hit.metadata["topic"] if hit.metadata else "-"
        print(f"{hit.distance:.2f}  [{topic}]  {hit.text}")


def main() -> None:
    collection = get_collection(COLLECTION_NAME)

    metadatas: list[Metadata] = [{"topic": doc.topic} for doc in DOCUMENTS]
    add_chunks(
        collection,
        [doc.text for doc in DOCUMENTS],
        id_prefix="doc",
        metadatas=metadatas,
    )
    print(f"Documents in collection: {collection.count()}")

    question: str = "How many vacation days do I get?"

    print_hits(f"'{question}'", search(collection, question))
    print_hits(
        f"'{question}', only IT documents",
        search(collection, question, where={"topic": "it"}),
    )


if __name__ == "__main__":
    main()
