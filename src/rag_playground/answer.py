from anthropic import Anthropic
from anthropic.types import ModelParam, ToolParam
from chromadb import Collection
from pydantic import BaseModel, Field

from rag_playground.vector_store import SearchHit, search

ANSWER_MODEL: ModelParam = "claude-haiku-5-5"

SYSTEM_PROMPT: str = (
    "You answer questions about company documents. Use only the information in "
    "the sources provided. Do not use your general knowledge, and do not guess. "
    "If the sources do not contain the answer, set found to false and say that "
    "the documents do not cover this question. Keep the answer short and "
    "concrete, and list the sections you used."
)


class RagAnswer(BaseModel):
    answer: str = Field(
        description="The answer to the question, based only on the sources."
    )
    sources: list[str] = Field(
        description="The section names of the sources the answer is based on."
    )
    found: bool = Field(
        description="False if the sources do not contain the answer to the question."
    )


ANSWER_TOOL: ToolParam = {
    "name": "submit_answer",
    "description": (
        "Submits the answer to the user's question, based only on the provided "
        "sources, together with the sections it was taken from."
    ),
    "input_schema": RagAnswer.model_json_schema(),
}


def _build_source(hit: SearchHit) -> str:
    section: str = "Unknown"

    if hit.metadata is not None:
        section = str(hit.metadata.get("section", section))

    return f'<source section="{section}">\n{hit.text}\n</source>'


def _build_sources(hits: list[SearchHit]) -> str:
    return "\n\n".join(_build_source(hit) for hit in hits)


def answer_question(
    client: Anthropic, collection: Collection, question: str, n_results: int = 4
) -> RagAnswer:
    hits: list[SearchHit] = search(collection, question, n_results)
    sources: str = _build_sources(hits)

    response = client.messages.create(
        model=ANSWER_MODEL,
        max_tokens=1000,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"<sources>\n{sources}\n</sources>\n\nQuestion: {question}",
            }
        ],
        tools=[ANSWER_TOOL],
        tool_choice={"type": "tool", "name": "submit_answer"},
    )

    tool_use = next(
        (block for block in response.content if block.type == "tool_use"), None
    )

    if tool_use is None:
        raise ValueError("Claude did not return a answer.")

    return RagAnswer.model_validate(tool_use.input)
