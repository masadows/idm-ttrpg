"""Embeddingi przez endpoint `/v1/embeddings` zgodny z OpenAI.

Embedding zapytania i dokumentu liczymy INACZEJ: modele takie jak qwen3-embedding są trenowane
asymetrycznie – zapytanie dostaje instrukcję opisującą zadanie, dokument nie. Pominięcie
instrukcji zwykle obniża jakość retrievalu o kilka punktów procentowych.

Wektory sparse BM25 (dla hybrid search) liczy lokalnie FastEmbed - bez serwera i bez GPU.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from qdrant_client import models

from rag.config import BM25_MODEL, Settings
from rag.llm import embed_client

BATCH_SIZE = 32


def embed_documents(texts: list[str], settings: Settings) -> list[list[float]]:
    """Embeddingi dokumentów (chunków), wysyłane w paczkach po `BATCH_SIZE`."""
    client = embed_client(settings)
    vectors: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        response = client.embeddings.create(model=settings.embed_model, input=batch)
        vectors += [item.embedding for item in response.data]
    return vectors


def format_query(query: str, instruction: str) -> str:
    """Format zapytania zalecany dla qwen3-embedding: `Instruct: ...\\nQuery: ...`."""
    if not instruction:
        return query
    return f"Instruct: {instruction}\nQuery: {query}"


def embed_query(query: str, settings: Settings) -> list[float]:
    """Embedding pojedynczego zapytania (z instrukcją, jeśli skonfigurowana)."""
    client = embed_client(settings)
    text = format_query(query, settings.embed_query_instruction)
    response = client.embeddings.create(model=settings.embed_model, input=[text])
    return response.data[0].embedding


# --- BM25 (sparse) ---

BM25_OPTIONS: dict[str, Any] = {"language": "english", "disable_stemmer": True}


@lru_cache(maxsize=1)
def _bm25() -> Any:
    """Model BM25 z FastEmbed, (pobierany raz z Hugging Face)."""
    from fastembed import SparseTextEmbedding

    return SparseTextEmbedding(BM25_MODEL, **BM25_OPTIONS)


def _to_sparse(embedding: Any) -> models.SparseVector:
    return models.SparseVector(indices=embedding.indices.tolist(), values=embedding.values.tolist())


def embed_sparse_documents(texts: list[str]) -> list[models.SparseVector]:
    """Wektory BM25 chunków, waga tokenu = częstośc w chunku znormalizowana długością (TF)."""
    return [_to_sparse(e) for e in _bm25().embed(texts)]


def embed_sparse_query(query: str) -> models.SparseVector:
    """Wektor BM25 zapytania: każdy token z wagą 1 (IDF dokłada Qdrant przy wyszukiwaniu)."""
    return _to_sparse(next(iter(_bm25().query_embed(query))))
