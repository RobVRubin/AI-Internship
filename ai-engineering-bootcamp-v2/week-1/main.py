"""Week 1 live demo — five stages in one file, built up live in class.

Week 2 extends this same service into a document-grounded RAG API:
  POST /ingest    text + document_id -> chunk -> embed -> upsert to the vector store
  POST /retrieve  question -> top-k chunks + scores, no LLM (test retrieval first)
  POST /ask       now retrieves, grounds (cite chunk IDs, refuse when missing), then
                  generates. Send "use_rag": false to get the original Week 1 behaviour.
"""

import os
import time
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

# Load .env from this folder so the key is found regardless of shell working directory.
_ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(_ENV_PATH)

import rag  # noqa: E402 — after load_dotenv so .env settings apply

# Reuse one client so TLS handshakes are not repeated on every request.
app = FastAPI()
client = OpenAI()  # Reads OPENAI_API_KEY from the environment; never hardcode keys.

# Stage 4 default — strong general model; swap at request time for the live demo.
DEFAULT_MODEL = "gpt-4o"

# Stage 5 — per-1K-token input/output USD (derived from OpenAI list prices).
MODEL_PRICES_PER_1K: dict[str, tuple[float, float]] = {
    "gpt-4o": (0.0025, 0.01),
    "gpt-4o-mini": (0.00015, 0.0006),
    "o3-mini": (0.0011, 0.0044),
}


class Answer(BaseModel):
    """Structured model output — this is what turns a chatbot into a component."""

    answer: str
    confidence: float = Field(ge=0.0, le=1.0)
    sources_needed: bool


class AskRequest(BaseModel):
    """Typed request body so bad input is rejected before we spend tokens."""

    question: str = Field(min_length=1)
    force_bad: bool = False  # Stage 3 demo knob — first attempt breaks schema on purpose.
    model: str | None = None  # Stage 4 — optional override to swap models live.
    use_rag: bool = True  # Week 2 — answer from ingested docs; False = Week 1 behaviour.
    top_k: int = Field(default=4, ge=1, le=10)  # Week 2 — chunks to retrieve.


class AskResponse(BaseModel):
    """Typed response so callers always get the same shape back."""

    answer: Answer
    tokens_used: int
    model: str
    latency_ms: int
    cost_usd: float


def compute_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Turn real usage into dollars — same prompt, different model, different cost."""

    prices = MODEL_PRICES_PER_1K.get(model, MODEL_PRICES_PER_1K[DEFAULT_MODEL])
    input_per_1k, output_per_1k = prices
    return (prompt_tokens / 1000 * input_per_1k) + (completion_tokens / 1000 * output_per_1k)


def call_model_structured(question: str, model: str) -> tuple[Answer, int, int, int]:
    """
    Stage 2 center: OpenAI structured output forces exactly the Answer schema.
    Returns parsed answer plus token counts from billing metadata.
    """

    completion = client.chat.completions.parse(
        model=model,
        messages=[{"role": "user", "content": question}],
        response_format=Answer,
    )

    parsed = completion.choices[0].message.parsed
    if parsed is None:
        raise ValueError("Model returned no parseable structured output")

    usage = completion.usage
    total = usage.total_tokens if usage else 0
    prompt_tokens = usage.prompt_tokens if usage else 0
    completion_tokens = usage.completion_tokens if usage else 0
    return parsed, total, prompt_tokens, completion_tokens


def call_model_unsafe(question: str, model: str) -> tuple[Answer, int, int, int]:
    """
    Stage 3 demo path: free-form JSON call, then validate locally.
    The bad instruction makes confidence a string so Pydantic rejects it reliably.
    """

    completion = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": (
                    f"{question}\n\n"
                    "Reply with ONLY a JSON object using keys answer, confidence, sources_needed. "
                    "Set confidence to the string 'very high' (not a number)."
                ),
            }
        ],
    )

    raw = completion.choices[0].message.content or ""
    # Guardrail: refuse malformed output instead of passing it through to clients.
    answer = Answer.model_validate_json(raw)

    usage = completion.usage
    total = usage.total_tokens if usage else 0
    prompt_tokens = usage.prompt_tokens if usage else 0
    completion_tokens = usage.completion_tokens if usage else 0
    return answer, total, prompt_tokens, completion_tokens


def ask_week1(body: AskRequest) -> AskResponse:
    """Week 1 path, unchanged: structured output, guardrails, and cost visibility."""

    model = body.model or DEFAULT_MODEL
    last_error: str | None = None

    # Stage 3: one retry keeps the logic legible while still protecting callers.
    for attempt in range(2):
        try:
            start = time.perf_counter()

            # First attempt with force_bad uses the unsafe path; retry uses structured output.
            use_bad_path = body.force_bad and attempt == 0
            if use_bad_path:
                answer, tokens_used, prompt_tokens, completion_tokens = call_model_unsafe(
                    body.question, model
                )
            else:
                answer, tokens_used, prompt_tokens, completion_tokens = call_model_structured(
                    body.question, model
                )

            latency_ms = int((time.perf_counter() - start) * 1000)
            cost_usd = compute_cost_usd(model, prompt_tokens, completion_tokens)

            return AskResponse(
                answer=answer,
                tokens_used=tokens_used,
                model=model,
                latency_ms=latency_ms,
                cost_usd=round(cost_usd, 6),
            )
        except (ValidationError, ValueError) as exc:
            last_error = str(exc)
            continue

    # Clean failure — never leak a half-parsed response to the client.
    raise HTTPException(
        status_code=502,
        detail=f"Model response failed schema validation after retry: {last_error}",
    )


# =============================================================== Week 2 — RAG

REFUSAL_TEXT = "I don't know. The ingested documents don't contain the answer."

# If even the best chunk scores below this, refuse without calling the LLM.
MIN_RETRIEVAL_SCORE = float(os.getenv("MIN_RETRIEVAL_SCORE", "0.2"))

GROUNDING_PROMPT = """You answer questions using ONLY the context chunks below.

Rules:
- Use only facts stated in the chunks. Do not use outside knowledge.
- Cite every chunk you used by its exact chunk ID in cited_chunk_ids.
- If the chunks do not contain the answer, set refused to true, leave
  cited_chunk_ids empty, and set answer to: "{refusal}"
- Keep the answer short and factual.

Context chunks:
{context}
"""

_store = None  # created on first use so the service starts even if Pinecone is slow


def get_store():
    global _store
    if _store is None:
        _store = rag.make_store()
    return _store


class IngestRequest(BaseModel):
    """Plain text plus a document_id; the same document_id re-ingested replaces the old chunks."""

    text: str = Field(min_length=1)
    document_id: str = Field(min_length=1, max_length=200, pattern=r"^[A-Za-z0-9._\-]+$")
    source: str | None = None  # optional label, e.g. a file name or URL
    chunk_size: int = Field(default=rag.DEFAULT_CHUNK_SIZE, ge=100, le=4000)
    chunk_overlap: int = Field(default=rag.DEFAULT_CHUNK_OVERLAP, ge=0, le=1000)


class IngestResponse(BaseModel):
    document_id: str
    chunks_ingested: int
    chunk_ids: list[str]
    stale_chunks_removed: int
    vector_store: str
    embedding_model: str
    tokens_used: int
    cost_usd: float


class RetrieveRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=4, ge=1, le=10)


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    score: float
    text: str
    source: str | None = None


class RetrieveResponse(BaseModel):
    question: str
    top_k: int
    chunks: list[RetrievedChunk]
    vector_store: str
    tokens_used: int
    cost_usd: float


class RagAnswer(BaseModel):
    """What the model must return for a grounded answer."""

    answer: str
    cited_chunk_ids: list[str]
    refused: bool
    confidence: float = Field(ge=0.0, le=1.0)


class RagAskResponse(BaseModel):
    answer: RagAnswer
    sources: list[RetrievedChunk]
    tokens_used: int  # embedding + chat tokens
    model: str
    latency_ms: int
    cost_usd: float  # embedding + chat cost


def _retrieve(question: str, top_k: int) -> tuple[list[RetrievedChunk], int]:
    vectors, tokens = rag.embed_texts(client, [question])
    matches = get_store().query(vectors[0], top_k)
    chunks = [
        RetrievedChunk(
            chunk_id=m.chunk_id,
            document_id=m.document_id,
            score=round(m.score, 4),
            text=m.text,
            source=m.source,
        )
        for m in matches
    ]
    return chunks, tokens


@app.post("/ingest")
def ingest(body: IngestRequest) -> IngestResponse:
    """Chunk with overlap, embed with one locked model, upsert with metadata."""

    if body.chunk_overlap >= body.chunk_size:
        raise HTTPException(status_code=422, detail="chunk_overlap must be smaller than chunk_size")

    chunks = rag.chunk_text(body.text, body.chunk_size, body.chunk_overlap)
    if not chunks:
        raise HTTPException(status_code=422, detail="text has no content to ingest")

    vectors, tokens = rag.embed_texts(client, chunks)
    chunk_ids = [rag.make_chunk_id(body.document_id, i) for i in range(len(chunks))]
    rows = [
        (
            cid,
            vec,
            {
                "document_id": body.document_id,
                "chunk_index": i,
                "text": text,
                "source": body.source or body.document_id,
            },
        )
        for i, (cid, vec, text) in enumerate(zip(chunk_ids, vectors, chunks))
    ]

    store = get_store()
    store.upsert(rows)
    removed = store.delete_document_chunks(body.document_id, keep_ids=set(chunk_ids))

    return IngestResponse(
        document_id=body.document_id,
        chunks_ingested=len(chunks),
        chunk_ids=chunk_ids,
        stale_chunks_removed=removed,
        vector_store=store.name,
        embedding_model=rag.EMBEDDING_MODEL,
        tokens_used=tokens,
        cost_usd=round(rag.embedding_cost_usd(tokens), 8),
    )


@app.post("/retrieve")
def retrieve(body: RetrieveRequest) -> RetrieveResponse:
    """Retrieval only, no LLM: check the right chunks come back before generating."""

    chunks, tokens = _retrieve(body.question, body.top_k)
    return RetrieveResponse(
        question=body.question,
        top_k=body.top_k,
        chunks=chunks,
        vector_store=get_store().name,
        tokens_used=tokens,
        cost_usd=round(rag.embedding_cost_usd(tokens), 8),
    )


def call_model_grounded(question: str, chunks: list[RetrievedChunk], model: str):
    context = "\n\n".join(
        f"[{c.chunk_id}] (document: {c.document_id})\n{c.text}" for c in chunks
    )
    completion = client.chat.completions.parse(
        model=model,
        messages=[
            {"role": "system", "content": GROUNDING_PROMPT.format(refusal=REFUSAL_TEXT, context=context)},
            {"role": "user", "content": question},
        ],
        response_format=RagAnswer,
    )
    parsed = completion.choices[0].message.parsed
    if parsed is None:
        raise ValueError("Model returned no parseable structured output")
    usage = completion.usage
    return (
        parsed,
        usage.total_tokens if usage else 0,
        usage.prompt_tokens if usage else 0,
        usage.completion_tokens if usage else 0,
    )


def check_citations(answer: RagAnswer, chunks: list[RetrievedChunk]) -> RagAnswer:
    """Guardrail: an answer must cite only chunks we actually retrieved."""

    retrieved = {c.chunk_id for c in chunks}
    if answer.refused:
        return RagAnswer(answer=REFUSAL_TEXT, cited_chunk_ids=[], refused=True, confidence=answer.confidence)
    if not answer.cited_chunk_ids:
        raise ValueError("Answer did not cite any chunk")
    unknown = [cid for cid in answer.cited_chunk_ids if cid not in retrieved]
    if unknown:
        raise ValueError(f"Answer cited chunks that were not retrieved: {unknown}")
    return answer


def ask_rag(body: AskRequest) -> RagAskResponse:
    model = body.model or DEFAULT_MODEL
    start = time.perf_counter()

    chunks, embed_tokens = _retrieve(body.question, body.top_k)
    embed_cost = rag.embedding_cost_usd(embed_tokens)

    # Nothing relevant in the store: refuse without paying for a chat call.
    if not chunks or chunks[0].score < MIN_RETRIEVAL_SCORE:
        return RagAskResponse(
            answer=RagAnswer(answer=REFUSAL_TEXT, cited_chunk_ids=[], refused=True, confidence=1.0),
            sources=chunks,
            tokens_used=embed_tokens,
            model=model,
            latency_ms=int((time.perf_counter() - start) * 1000),
            cost_usd=round(embed_cost, 6),
        )

    total_tokens = embed_tokens
    total_cost = embed_cost
    last_error: str | None = None

    # Same one-retry guardrail as Week 1, now also checking citations.
    for attempt in range(2):
        try:
            answer, tokens, prompt_tokens, completion_tokens = call_model_grounded(
                body.question, chunks, model
            )
            total_tokens += tokens
            total_cost += compute_cost_usd(model, prompt_tokens, completion_tokens)

            if body.force_bad and attempt == 0:
                # Demo knob: fake a hallucinated citation so the guardrail fires.
                answer.refused = False
                answer.cited_chunk_ids = [*answer.cited_chunk_ids, "made-up-doc::9999"]

            answer = check_citations(answer, chunks)
            return RagAskResponse(
                answer=answer,
                sources=chunks,
                tokens_used=total_tokens,
                model=model,
                latency_ms=int((time.perf_counter() - start) * 1000),
                cost_usd=round(total_cost, 6),
            )
        except (ValidationError, ValueError) as exc:
            last_error = str(exc)
            continue

    raise HTTPException(
        status_code=502,
        detail=f"Grounded answer failed validation after retry: {last_error}",
    )


@app.post("/ask")
def ask(body: AskRequest) -> AskResponse | RagAskResponse:
    """Week 2: retrieve, ground, cite, refuse. Send use_rag=false for the Week 1 answer."""

    if body.use_rag:
        return ask_rag(body)
    return ask_week1(body)


@app.get("/health")
def health() -> dict:
    """Quick check that the service is up and which vector store it is using."""

    store = get_store()
    try:
        chunks = store.count()
    except Exception as exc:  # noqa: BLE001 — health should report, not crash
        chunks = f"unavailable: {exc}"
    return {"status": "ok", "vector_store": store.name, "chunks_stored": chunks}
