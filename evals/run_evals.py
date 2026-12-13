from pathlib import Path
from typing import NamedTuple

from anthropic import Anthropic
from chromadb import Collection
from dotenv import load_dotenv
from pydantic import BaseModel, TypeAdapter

from rag_playground.answer import RagAnswer, answer_question
from rag_playground.ingest import ingest_file
from rag_playground.vector_store import get_collection

COLLECTION_NAME: str = "documents"
QUESTIONS_PATH: Path = Path("evals/questions.json")
DOCUMENT_PATHS: list[Path] = [
    Path("exercises/data/handbook.md"),
    Path("exercises/data/it-guide.md"),
]


class EvalCase(BaseModel):
    question: str
    found: bool
    expected_section: str | None
    expected_facts: list[str]


class EvalResult(NamedTuple):
    case: EvalCase
    answer: RagAnswer
    found_ok: bool
    section_ok: bool | None
    facts_ok: bool | None


def load_cases(path: Path) -> list[EvalCase]:
    return TypeAdapter(list[EvalCase]).validate_json(path.read_text(encoding="utf-8"))


def evaluate(client: Anthropic, collection: Collection, case: EvalCase) -> EvalResult:
    answer = answer_question(client, collection, case.question)

    found_ok: bool = answer.found == case.found
    section_ok: bool | None = None
    facts_ok: bool | None = None

    if case.expected_section is not None:
        section_ok = case.expected_section in answer.sources

    if case.expected_facts:
        answer_text: str = answer.answer.lower()
        facts_ok = all(fact.lower() in answer_text for fact in case.expected_facts)

    return EvalResult(case, answer, found_ok, section_ok, facts_ok)


def failed(result: EvalResult) -> bool:
    return False in (result.found_ok, result.section_ok, result.facts_ok)


def print_failure(result: EvalResult) -> None:
    case = result.case
    answer = result.answer

    print(f"\nFAILED: {case.question}")
    print(f"  found:   {result.found_ok}  (expected {case.found}, got {answer.found})")
    print(
        f"  section: {result.section_ok}  "
        f"(expected {case.expected_section}, got {answer.sources})"
    )
    print(f"  facts:   {result.facts_ok}  (expected {case.expected_facts})")
    print(f"  answer:  {answer.answer}")


def print_score(name: str, values: list[bool | None]) -> None:
    tested: list[bool] = [value for value in values if value is not None]
    print(f"{name:<8} {sum(tested)}/{len(tested)}")


def main() -> None:
    load_dotenv()
    client: Anthropic = Anthropic()

    collection: Collection = get_collection(COLLECTION_NAME)

    for path in DOCUMENT_PATHS:
        ingest_file(collection, path)

    cases: list[EvalCase] = load_cases(QUESTIONS_PATH)
    results: list[EvalResult] = []

    for index, case in enumerate(cases, start=1):
        print(f"Evaluating {index}/{len(cases)}: {case.question}")
        results.append(evaluate(client, collection, case))

    failures: list[EvalResult] = [result for result in results if failed(result)]

    for result in failures:
        print_failure(result)

    print(
        f"\n{len(failures)} of {len(results)} questions had at least one failed check."
    )
    print_score("found", [r.found_ok for r in results])
    print_score("section", [r.section_ok for r in results])
    print_score("facts", [r.facts_ok for r in results])


if __name__ == "__main__":
    main()
