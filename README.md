# RAG Playground

A small retrieval-augmented generation (RAG) system in Python. It answers questions about your own documents, using only the information in them, and names the sections its answer is based on. If the documents don't contain the answer, it says so instead of guessing.

Built to learn how RAG works from the ground up: embeddings, a vector database, chunking, grounded answers with Claude, and evals that measure how often the system is right.

## How it works

**Ingestion** (once, whenever documents change):

```
documents → chunks (one per paragraph, with its section heading) → embeddings → Chroma
```

**Answering** (for every question):

```
question → find the 4 most relevant chunks → Claude answers from them → answer + sources
```

Claude returns the answer as structured output with three fields: the answer, the sections it used, and whether the documents contained the answer at all.

## Requirements

- Python 3.14 or newer
- [uv](https://docs.astral.sh/uv/)
- An [Anthropic API key](https://console.anthropic.com) for answering questions (ingestion runs locally and needs no key)

## Installation

```powershell
uv sync
```

Create a `.env` file in the project root:

```
ANTHROPIC_API_KEY=your-key-here
```

## Usage

Load documents into the database, either a single file or a whole folder (`.md` and `.txt`):

```powershell
uv run rag-playground ingest exercises/data
```

Ask a question:

```powershell
uv run rag-playground ask "When do I need a doctor's note?"
```

```
Question: When do I need a doctor's note?

A doctor's certificate is required from the fourth day of sick leave onward. If you get sick during your vacation, the sick days are not counted as vacation days, provided you submit a doctor's certificate.

Sources: Sick Leave
```

A question the documents don't answer:

```powershell
uv run rag-playground ask "When is the Christmas party?"
```

```
Question: When is the Christmas party?

No answer found in the documents.
The documents do not cover this question. There is no information about the date of the Christmas party in the provided sources.
```

## Web API

The same functionality is also available as a web API, built with FastAPI.

Start the server:

```powershell
uv run uvicorn rag_playground.api:app --reload
```

Interactive documentation is available at http://127.0.0.1:8000/docs, where you can try every endpoint in the browser.

### Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Checks whether the server is running |
| `POST` | `/ingest` | Uploads a document (`.md` or `.txt`) and adds it to the database |
| `POST` | `/ask` | Answers a question based on the ingested documents |

### Upload a document

```powershell
curl.exe -F "file=@exercises/data/handbook.md" http://127.0.0.1:8000/ingest
```

```json
{"source": "handbook.md", "chunks": 15}
```<>

### Ask a question

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask `
  -ContentType "application/json" `
  -Body '{"question": "When do I need a doctor''s note?"}'
```

```json
{
  "answer": "A doctor's certificate is required from the fourth day of sick leave onward.",
  "sources": ["Sick Leave"],
  "found": true
}
```

### Errors

| Status | When |
|---|---|
| `400` | The uploaded file is not a `.md` or `.txt` file, not valid UTF-8 text, or empty |
| `422` | The request is missing a required field, for example the question |
| `503` | No documents have been ingested yet, or no Anthropic API key is configured |

## Evals

The test set in `evals/questions.json` contains 23 questions about two example documents, an employee handbook and an IT guide. Each question defines what a correct result looks like:

- whether the documents contain an answer at all
- which section the answer must come from
- facts that must appear in the answer

The questions cover different difficulties: simple lookups, paraphrased questions, calculations, answers spread across two chunks, questions whose topic appears in both documents with different rules, and questions the documents don't answer.

Run the evals:

```powershell
uv run evals/run_evals.py
```

### Results

| Configuration | Questions passed |
|---|---|
| Section chunking, 4 results | 23/23 |
| Section chunking, 1 result | 21/23 |

With only one retrieved chunk, questions whose answer is spread across several chunks or documents fail. With four, all pass.

## Design decisions

- **Chunking by section.** Each paragraph becomes one chunk, prefixed with its section heading. Fixed-size chunks cut sentences in half, and a paragraph on its own often doesn't say what topic it belongs to. Three chunking strategies are compared in `exercises/04_compare_chunking.py`.
- **Grounded answers.** The system prompt allows Claude to use only the retrieved sources. A `found` field lets it say explicitly that the documents don't contain the answer.
- **Sources from metadata.** The section of each chunk is stored at ingestion, so every answer can name where its information came from.

## Project structure

```
src/rag_playground/
├── __main__.py      # command line interface (ingest, ask)
├── api.py           # web API (FastAPI)
├── chunking.py      # chunking strategies
├── ingest.py        # loads documents into the database
├── vector_store.py  # Chroma setup, storing and searching
└── answer.py        # grounded answers with Claude

exercises/           # step-by-step exercises: embeddings, Chroma, chunking
evals/               # test questions and the eval script
```

## Roadmap

- Splitting questions that ask several things into sub-questions before searching
- Letting Claude judge answers in the evals, instead of only checking for exact facts
- Support for PDF documents