"""Week 2 — the RAG layer that sits in front of the Week 1 /ask handler.

Three pieces, kept small on purpose:
  1. chunk_text()   split a document into overlapping chunks
  2. embed_texts()  turn text into vectors with one locked embedding model
  3. a vector store  Pinecone in production, an in-memory store for local tests

Pinecone is used when PINECONE_API_KEY is set. Without it the service falls back
to an in-memory store, which is fine for local testing but is wiped on every
restart (Render's free plan restarts often), so set the key on Render.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field

# Lock the embedding model early: ingest and query MUST use the same model,
# or the vector dimensions (and meaning) won't match.
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536
EMBEDDING_PRICE_PER_1K = 0.00002  # USD per 1K input tokens (OpenAI list price)

DEFAULT_CHUNK_SIZE = 800  # characters
DEFAULT_CHUNK_OVERLAP = 120  # characters (~15%)

PINECONE_INDEX = os.getenv("PINECONE_INDEX", "week2-rag")
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "default")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")


# ---------------------------------------------------------------- chunking


def _split_long(text: str, size: int) -> list[str]:
    """Split one oversized piece at sentence ends, then at spaces, never mid-word."""

    sentences = re.split(r"(?<=[.!?])\s+", text)
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > size:
            # A single huge sentence: fall back to word boundaries.
            words = sentence.split(" ")
            for word in words:
                if current and len(current) + 1 + len(word) > size:
                    pieces.append(current)
                    current = word
                else:
                    current = f"{current} {word}".strip()
            continue
        if current and len(current) + 1 + len(sentence) > size:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def _tail(text: str, overlap: int) -> str:
    """Last `overlap` characters of text, snapped forward to a word boundary."""

    if overlap <= 0 or len(text) <= overlap:
        return text if overlap > 0 else ""
    tail = text[-overlap:]
    space = tail.find(" ")
    return tail[space + 1 :] if space != -1 else tail


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """
    Recursive-style chunking: paragraphs first, then sentences, then words.
    Each chunk after the first starts with the tail of the previous chunk,
    so a fact sitting on a boundary is not orphaned.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []

    # Leave room for the overlap so chunks stay close to chunk_size.
    body_size = chunk_size - chunk_overlap
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    pieces: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) > body_size:
            pieces.extend(_split_long(paragraph, body_size))
        else:
            pieces.append(paragraph)

    # Pack small pieces together up to body_size.
    bodies: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + 2 + len(piece) > body_size:
            bodies.append(current)
            current = piece
        else:
            current = f"{current}\n\n{piece}" if current else piece
    if current:
        bodies.append(current)

    chunks: list[str] = []
    for i, body in enumerate(bodies):
        if i == 0 or chunk_overlap == 0:
            chunks.append(body)
        else:
            chunks.append(f"{_tail(bodies[i - 1], chunk_overlap)} {body}".strip())
    return chunks


def make_chunk_id(document_id: str, index: int) -> str:
    """Stable chunk IDs: re-ingesting a document overwrites its old chunks."""

    return f"{document_id}::{index:04d}"


# ---------------------------------------------------------------- embeddings


def embed_texts(client, texts: list[str]) -> tuple[list[list[float]], int]:
    """Embed a batch of texts. Returns vectors plus the tokens billed."""

    if not texts:
        return [], 0
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    vectors = [item.embedding for item in sorted(response.data, key=lambda d: d.index)]
    tokens = response.usage.total_tokens if response.usage else 0
    return vectors, tokens


def embedding_cost_usd(tokens: int) -> float:
    return tokens / 1000 * EMBEDDING_PRICE_PER_1K


# ---------------------------------------------------------------- vector stores


@dataclass
class Match:
    chunk_id: str
    score: float
    document_id: str
    text: str
    source: str | None = None


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


@dataclass
class MemoryStore:
    """In-memory vector store for local runs and tests. Lost on restart."""

    name: str = "memory"
    _rows: dict[str, tuple[list[float], dict]] = field(default_factory=dict)

    def upsert(self, rows: list[tuple[str, list[float], dict]]) -> None:
        for chunk_id, vector, metadata in rows:
            self._rows[chunk_id] = (vector, metadata)

    def delete_document_chunks(self, document_id: str, keep_ids: set[str]) -> int:
        stale = [
            cid
            for cid, (_, meta) in self._rows.items()
            if meta.get("document_id") == document_id and cid not in keep_ids
        ]
        for cid in stale:
            del self._rows[cid]
        return len(stale)

    def query(self, vector: list[float], top_k: int) -> list[Match]:
        scored = [
            Match(
                chunk_id=cid,
                score=_cosine(vector, vec),
                document_id=meta.get("document_id", ""),
                text=meta.get("text", ""),
                source=meta.get("source"),
            )
            for cid, (vec, meta) in self._rows.items()
        ]
        scored.sort(key=lambda m: m.score, reverse=True)
        return scored[:top_k]

    def count(self) -> int:
        return len(self._rows)


class PineconeStore:
    """Pinecone serverless index. Creates the index on first use if missing."""

    name = "pinecone"

    def __init__(self, api_key: str):
        from pinecone import Pinecone, ServerlessSpec  # imported lazily

        self._pc = Pinecone(api_key=api_key)
        if not self._pc.has_index(PINECONE_INDEX):
            self._pc.create_index(
                name=PINECONE_INDEX,
                dimension=EMBEDDING_DIM,
                metric="cosine",
                spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
            )
        self._index = self._pc.Index(PINECONE_INDEX)

    def upsert(self, rows: list[tuple[str, list[float], dict]]) -> None:
        vectors = [{"id": cid, "values": vec, "metadata": meta} for cid, vec, meta in rows]
        for start in range(0, len(vectors), 100):  # stay under request size limits
            self._index.upsert(vectors=vectors[start : start + 100], namespace=PINECONE_NAMESPACE)

    def delete_document_chunks(self, document_id: str, keep_ids: set[str]) -> int:
        stale: list[str] = []
        for page in self._index.list(prefix=f"{document_id}::", namespace=PINECONE_NAMESPACE):
            # Newer SDKs yield pages with .vectors (items with .id); older ones yield ID lists.
            items = page.vectors if hasattr(page, "vectors") else page
            ids = [getattr(item, "id", item) for item in items]
            stale.extend(cid for cid in ids if cid not in keep_ids)
        if stale:
            self._index.delete(ids=stale, namespace=PINECONE_NAMESPACE)
        return len(stale)

    def query(self, vector: list[float], top_k: int) -> list[Match]:
        result = self._index.query(
            vector=vector,
            top_k=top_k,
            include_metadata=True,
            namespace=PINECONE_NAMESPACE,
        )
        matches = []
        for m in result.matches:
            meta = m.metadata or {}
            matches.append(
                Match(
                    chunk_id=m.id,
                    score=float(m.score),
                    document_id=meta.get("document_id", ""),
                    text=meta.get("text", ""),
                    source=meta.get("source"),
                )
            )
        return matches

    def count(self) -> int:
        stats = self._index.describe_index_stats()
        ns = (stats.namespaces or {}).get(PINECONE_NAMESPACE)
        return int(ns.vector_count) if ns else 0


def make_store():
    """Pinecone if PINECONE_API_KEY is set, otherwise in-memory."""

    api_key = os.getenv("PINECONE_API_KEY")
    if api_key:
        return PineconeStore(api_key)
    return MemoryStore()
