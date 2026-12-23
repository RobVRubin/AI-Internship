"""Offline tests for the Week 2 RAG layer: no OpenAI or Pinecone calls, no keys needed.

Run (Windows PowerShell, from the week-1 folder):
  python -m pytest test_rag_offline.py -q
"""

import hashlib
import math
import os
import re
from types import SimpleNamespace

os.environ.setdefault("OPENAI_API_KEY", "test-key-not-used")
os.environ.pop("PINECONE_API_KEY", None)  # force the in-memory store

from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402
import rag  # noqa: E402

WORDS = re.compile(r"[a-z]+")


def fake_vector(text: str) -> list[float]:
    """Bag-of-words hashed into 64 dims: similar words -> similar vectors."""

    vec = [0.0] * 64
    for word in WORDS.findall(text.lower()):
        if len(word) > 3:
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class FakeEmbeddings:
    def create(self, model, input):
        assert model == rag.EMBEDDING_MODEL
        data = [SimpleNamespace(index=i, embedding=fake_vector(t)) for i, t in enumerate(input)]
        return SimpleNamespace(data=data, usage=SimpleNamespace(total_tokens=10 * len(input)))


class FakeChat:
    """Answers from the top chunk if it shares a keyword with the question, else refuses."""

    def __init__(self):
        self.completions = self

    def parse(self, model, messages, response_format):
        system, question = messages[0]["content"], messages[1]["content"]
        ids = re.findall(r"^\[([^\]]+)\]", system, flags=re.M)
        q_words = {w for w in WORDS.findall(question.lower()) if len(w) > 4}
        hit = next((cid for cid in ids if q_words & set(WORDS.findall(system.lower()))), None)
        if "remote" in question.lower() and hit:
            parsed = main.RagAnswer(answer="Up to three days a week.", cited_chunk_ids=[ids[0]], refused=False, confidence=0.9)
        else:
            parsed = main.RagAnswer(answer="n/a", cited_chunk_ids=[], refused=True, confidence=0.8)
        usage = SimpleNamespace(total_tokens=100, prompt_tokens=80, completion_tokens=20)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))], usage=usage)


main.client = SimpleNamespace(embeddings=FakeEmbeddings(), chat=FakeChat())
main._store = rag.MemoryStore()
api = TestClient(main.app)

HANDBOOK = open(os.path.join(os.path.dirname(__file__), "sample_docs", "handbook.md"), encoding="utf-8").read()


# ------------------------------------------------------------------ chunking


def test_chunks_respect_size_and_overlap():
    chunks = rag.chunk_text(HANDBOOK, chunk_size=300, chunk_overlap=60)
    assert len(chunks) > 3
    assert all(len(c) <= 300 for c in chunks)
    # Each chunk after the first starts with words from the end of the previous one.
    first_words = chunks[1].split(" ")[0]
    assert first_words in chunks[0]


def test_chunking_never_splits_words():
    text = "alpha " * 500
    for c in rag.chunk_text(text, chunk_size=200, chunk_overlap=20):
        assert set(c.split()) == {"alpha"}


def test_bad_overlap_rejected():
    r = api.post("/ingest", json={"text": "x" * 50, "document_id": "d", "chunk_size": 200, "chunk_overlap": 200})
    assert r.status_code == 422


# ------------------------------------------------------------------ endpoints


def test_ingest_then_retrieve_then_ask():
    r = api.post("/ingest", json={"text": HANDBOOK, "document_id": "handbook", "chunk_size": 400, "chunk_overlap": 60})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["chunks_ingested"] >= 3
    assert data["chunk_ids"][0] == "handbook::0000"
    assert data["vector_store"] == "memory"

    r = api.post("/retrieve", json={"question": "How many days can I work remotely each week?", "top_k": 3})
    assert r.status_code == 200
    chunks = r.json()["chunks"]
    assert len(chunks) == 3
    assert "remote" in chunks[0]["text"].lower()
    assert chunks[0]["score"] >= chunks[1]["score"]

    r = api.post("/ask", json={"question": "How many days can I work remotely each week?"})
    assert r.status_code == 200, r.text
    answer = r.json()["answer"]
    assert answer["refused"] is False
    assert answer["cited_chunk_ids"] and answer["cited_chunk_ids"][0].startswith("handbook::")
    assert r.json()["cost_usd"] > 0


def test_refusal_when_docs_do_not_answer():
    api.post("/ingest", json={"text": HANDBOOK, "document_id": "handbook"})
    r = api.post("/ask", json={"question": "What is the parental leave allowance in Brazil?"})
    assert r.status_code == 200
    answer = r.json()["answer"]
    assert answer["refused"] is True
    assert answer["cited_chunk_ids"] == []
    assert answer["answer"] == main.REFUSAL_TEXT


def test_reingest_replaces_old_chunks():
    api.post("/ingest", json={"text": HANDBOOK, "document_id": "shrink", "chunk_size": 200, "chunk_overlap": 20})
    r = api.post("/ingest", json={"text": "Only one short line now.", "document_id": "shrink"})
    assert r.json()["chunks_ingested"] == 1
    assert r.json()["stale_chunks_removed"] > 0
    remaining = [cid for cid in main._store._rows if cid.startswith("shrink::")]
    assert remaining == ["shrink::0000"]


def test_force_bad_citation_is_caught_and_retried():
    api.post("/ingest", json={"text": HANDBOOK, "document_id": "handbook"})
    r = api.post("/ask", json={"question": "How many days can I work remotely each week?", "force_bad": True})
    assert r.status_code == 200
    assert "made-up-doc::9999" not in r.json()["answer"]["cited_chunk_ids"]


def test_empty_store_refuses_without_chat_call():
    main._store = rag.MemoryStore()
    try:
        r = api.post("/ask", json={"question": "How many days can I work remotely?"})
        assert r.status_code == 200
        assert r.json()["answer"]["refused"] is True
        assert r.json()["tokens_used"] == 10  # embedding only, no chat tokens
    finally:
        main._store = rag.MemoryStore()


def test_invalid_document_id_rejected():
    r = api.post("/ingest", json={"text": "hello", "document_id": "bad id with spaces"})
    assert r.status_code == 422


def test_health():
    r = api.get("/health")
    assert r.status_code == 200
    assert r.json()["vector_store"] == "memory"
