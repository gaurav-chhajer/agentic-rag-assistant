import os
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from openai import OpenAI, OpenAIError
from pydantic import BaseModel, StringConstraints, ValidationError

from store import LOCAL_EMBEDDING_MODEL, VectorStore, local_embeddings
from workflow import Claim, build_workflow, format_context

Source = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
Document = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100_000)]
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class IngestRequest(BaseModel):
    source: Source
    text: Document


class AskRequest(BaseModel):
    question: Question


class Attempt(BaseModel):
    query: str
    passage_count: int
    outcome: Literal["verified", "retryable"]
    reason: str | None


class Answer(BaseModel):
    status: Literal["answered", "insufficient_evidence"]
    answer: str
    citations: list[Claim]
    attempts: list[Attempt]


class ProviderError(RuntimeError):
    pass


def create_app(*, store=None, structured=None) -> FastAPI:
    api = FastAPI(title="Agentic RAG Assistant")
    if store is None or structured is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if api_key:
            client = OpenAI(
                api_key=api_key, base_url="https://api.groq.com/openai/v1",
                timeout=30, max_retries=1,
            )
            chat_model = os.getenv("RAG_CHAT_MODEL", "openai/gpt-oss-20b")

            def structured(schema, instructions, data):
                result = client.responses.parse(
                    model=chat_model, instructions=instructions, input=format_context(data),
                    text_format=schema,
                )
                if result.output_parsed is None:
                    raise ProviderError("The model did not return a complete structured response.")
                return result.output_parsed

            store = VectorStore(
                Path(os.getenv("RAG_DB_PATH", "rag.sqlite3")),
                LOCAL_EMBEDDING_MODEL,
                local_embeddings,
            )
    graph = build_workflow(store.search, structured) if store is not None and structured else None

    @api.get("/health")
    def health():
        return {"status": "ready" if graph is not None else "missing_configuration"}

    @api.post("/documents", status_code=201)
    def ingest(request: IngestRequest):
        if graph is None:
            raise HTTPException(503, "Configure GROQ_API_KEY to ingest documents.")
        count = store.ingest(request.source, request.text)
        return {"source": request.source, "chunks": count}

    @api.post("/ask", response_model=Answer)
    def ask(request: AskRequest):
        if graph is None:
            raise HTTPException(503, "Configure GROQ_API_KEY to ask questions.")
        try:
            result = graph.invoke({"question": request.question})
        except (OpenAIError, ProviderError, ValidationError) as exc:
            raise HTTPException(502, "The model provider could not complete the request.") from exc
        if result["verified"]:
            claims = result["draft"].claims
            return Answer(
                status="answered",
                answer=" ".join(f"{claim.text} [{claim.passage_id}]" for claim in claims),
                citations=claims, attempts=result["trace"],
            )
        return Answer(
            status="insufficient_evidence",
            answer="I couldn't verify an answer from the indexed documents.",
            citations=[], attempts=result["trace"],
        )

    return api


app = create_app()
