# Agentic RAG Assistant

Index documents and ask questions through FastAPI. A LangGraph workflow calls a vector search tool, drafts cited claims, checks each quotation against its source, and asks a separate model call to verify support and answer coverage. If a check fails, the graph rewrites the query, increases the retrieval limit, and tries again. After three failed attempts, the API returns `insufficient_evidence` without releasing the draft.

## Run locally

Python 3.11+ and a Groq API key are required for live queries. Run these commands in this folder using PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
$env:GROQ_API_KEY = "<your key>"
.\.venv\Scripts\python -m uvicorn app:app
```

Open [Swagger UI](http://127.0.0.1:8000/docs) or run the example below.

```powershell
$document = @{source="travel-policy"; text="Employees must submit travel expense claims within 30 days of returning."}
Invoke-RestMethod http://127.0.0.1:8000/documents -Method Post -ContentType application/json -Body ($document | ConvertTo-Json)
$question = @{question="How soon after returning must employees submit travel expenses?"}
Invoke-RestMethod http://127.0.0.1:8000/ask -Method Post -ContentType application/json -Body ($question | ConvertTo-Json) | ConvertTo-Json -Depth 6
```

Try asking who approves claims to see the insufficient-evidence path. The response includes the search query, number of accumulated passages, and verification outcome for each attempt.

`POST /documents` accepts plain text and replaces the chunks for the same source and embedding model. SQLite persists the chunks and local hashed word vectors. Search ranks passages by cosine similarity over word overlap and is intended for small collections. `RAG_DB_PATH` overrides the database path. `RAG_CHAT_MODEL` defaults to `openai/gpt-oss-20b` and can be set to another Groq model that supports structured outputs. Reimport any sources indexed with the previous OpenAI embedding backend. Indexing stays local. Questions and retrieved passages go to Groq. Use the local bind address for this unauthenticated API. The model verifier can still make mistakes.

## Hosted demo

Vercel serves the FastAPI app from `app.py`. Set `GROQ_API_KEY` in the
project's environment variables. The demo indexes a bundled example policy in
temporary storage and serves Swagger UI at the root. Try asking how soon
employees must submit travel expense claims. Run the app locally to index your
own documents and keep them in a persistent SQLite file.

## Tests

```powershell
.\.venv\Scripts\python -m unittest discover -v
```

The tests exercise FastAPI, LangGraph, and SQLite using deterministic embeddings and scripted model responses.

A separate adapter test uses mocked HTTP responses to exercise the Groq API call path without credentials.
