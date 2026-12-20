def chunk_fixed(text: str, size: int, overlap: int) -> list[str]:
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size.")

    step: int = size - overlap
    chunks: list[str] = []

    for start in range(0, len(text), step):
        chunks.append(text[start : start + size])

        if start + size >= len(text):
            break

    return chunks


def is_heading(paragraph: str) -> bool:
    return paragraph.startswith("#")


def chunk_by_paragraph(text: str) -> list[str]:
    normalized: str = "\n".join(text.splitlines())
    paragraphs: list[str] = [chunk.strip() for chunk in normalized.split("\n\n")]
    return [paragraph for paragraph in paragraphs if paragraph]


def chunk_by_section(text: str) -> list[str]:
    chunks: list[str] = []
    current_heading: str = ""

    for paragraph in chunk_by_paragraph(text):
        if is_heading(paragraph):
            current_heading = paragraph
        else:
            chunks.append(
                f"{current_heading}\n\n{paragraph}" if current_heading else paragraph
            )

    return chunks
