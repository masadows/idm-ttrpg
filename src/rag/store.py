"""Vector store: Qdrant (serwer z docker-compose albo tryb lokalny bez Dockera).

`QDRANT_URL` może mieć postać:
- `http://localhost:6333` – serwer Qdrant (docker compose up),
- `local:./.qdrant`       – tryb embedded: dane w katalogu, bez Dockera (wolniejszy, jeden proces),
- `:memory:`              – w pamięci (testy).
"""

from __future__ import annotations

import atexit

from qdrant_client import QdrantClient, models

from rag.chunking import Chunk

DENSE = "dense"  # wektor z modelu embeddingów (cosine similarity)
BM25 = "bm25"  # wektor sparse (bag of words), wagi TF z FastEmbed, IDF liczy Qdrant

_clients: dict[str, QdrantClient] = {}


def get_client(url: str) -> QdrantClient:
    """Klient Qdranta dla `QDRANT_URL` (jeden na proces – tryb lokalny blokuje katalog z danymi)."""
    if url not in _clients:
        if url == ":memory:":
            _clients[url] = QdrantClient(location=":memory:")
        elif url.startswith("local:"):
            _clients[url] = QdrantClient(path=url.removeprefix("local:"))
        else:
            _clients[url] = QdrantClient(url=url, timeout=10)
    return _clients[url]


@atexit.register
def close_clients() -> None:
    """Zamyka klientów przy wyjściu (tryb lokalny zapisuje wtedy dane i zwalnia blokadę)."""
    for client in _clients.values():
        client.close()
    _clients.clear()


def ensure_collection(client: QdrantClient, name: str, dim: int, recreate: bool = False) -> None:
    """Tworzy kolekcję (odległość cosinusowa + BM25). Przy niezgodnym wymiarze rzuca czytelny błąd."""
    if recreate and client.collection_exists(name):
        client.delete_collection(name)
    if client.collection_exists(name):
        existing = client.get_collection(name).config.params.vectors
        size = existing[DENSE].size if isinstance(existing, dict) else None
        if size != dim:
            raise RuntimeError(
                f"Kolekcja {name!r} ma wektory o wymiarze {size}, a model embeddingów zwraca {dim}. "
                "Zmieniono EMBED_MODEL? Uruchom ingest z --recreate."
            )
        if not has_bm25(client, name):
            raise RuntimeError(
                f"Kolekcja {name!r} nie ma wektora sparse{BM25!r} (utworzona przed dodaniem hybrid search). "
                "Uruchom ingest z --recreate."
            )
        return
    client.create_collection(
        collection_name=name,
        vectors_config={DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE)},
        # IDF (rzadkość tokenu w kolekcji) Qdrant liczy sam i aktualizuje przy każdym upsercie.
        sparse_vectors_config={BM25: models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    # Indeksy payloadu przyspieszają filtrowanie po metadanych (metadata filtering).
    # Tryb lokalny ich nie obsługuje (filtruje bez indeksu), więc tam je pomijamy.
    if client.init_options.get("path") or client.init_options.get("location") == ":memory:":
        return
    for field_name in ("source", "chunking", "system", "doc_type", "role", "language"):
        client.create_payload_index(name, field_name, models.PayloadSchemaType.KEYWORD)


def has_bm25(client: QdrantClient, collection: str) -> bool:
    """Czy kolekcja ma wektor sparse BM25 (hybrid search)."""
    sparse = client.get_collection(collection).config.params.sparse_vectors or {}
    return BM25 in sparse


def upsert_chunks(
    client: QdrantClient,
    collection: str,
    chunks: list[Chunk],
    vectors: list[list[float]],
    sparse_vectors: list[models.SparseVector],
    embed_model: str,
) -> None:
    """Zapisuje chunki z oboma wektorami (dense i sparse); tekst i metadane lądują w payloadzie."""
    points = [
        models.PointStruct(
            id=chunk.id,
            vector={DENSE: vector, BM25: sparse},
            payload={"text": chunk.text, "embed_model": embed_model, **chunk.metadata},
        )
        for chunk, vector, sparse in zip(chunks, vectors, sparse_vectors, strict=True)
    ]
    for i in range(0, len(points), 256):
        client.upsert(collection_name=collection, points=points[i : i + 256])


def _sorted(points: list[models.ScoredPoint]) -> list[models.ScoredPoint]:
    """Sortuje malejąco po score, a remisy rozstrzyga po id punktu."""
    return sorted(points, key=lambda p: (-(p.score or 0.0), str(p.id)))


def search(
    client: QdrantClient,
    collection: str,
    vector: list[float],
    k: int,
    query_filter: models.Filter | None = None,
) -> list[models.ScoredPoint]:
    """Wyszukiwanie dense (najbliżsi sąsiedzi w przestrzeni embeddingów)."""
    _require_collection(client, collection)
    response = client.query_points(
        collection_name=collection,
        query=vector,
        using=DENSE,
        limit=k,
        query_filter=query_filter,
        with_payload=True,
    )
    return response.points


def search_hybrid(
    client: QdrantClient,
    collection: str,
    dense: list[float],
    sparse: models.SparseVector,
    k: int,
    candidates: int,
    query_filter: models.Filter | None = None,
) -> list[models.ScoredPoint]:
    """Wyszukiwanie hybrydowe (dense + sparse) w Qdrant API: dwa wyszukiwania z fuzją RRF."""
    _require_collection(client, collection)
    if not has_bm25(client, collection):
        raise RuntimeError(
            f"Kolekcja {collection!r} nie ma wektora sparse BM25 (utworzona przed dodaniem hybrid search)."
            " Uruchom ingest z --recreate."
        )
    response = client.query_points(
        collection_name=collection,
        prefetch=[
            models.Prefetch(query=dense, using=DENSE, limit=candidates, filter=query_filter),
            models.Prefetch(query=sparse, using=BM25, limit=candidates, filter=query_filter),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=2 * candidates,
        with_payload=True,
    )
    return _sorted(response.points)[:k]


def _require_collection(client: QdrantClient, collection: str) -> None:
    if not client.collection_exists(collection):
        raise RuntimeError(f"Kolekcja {collection!r} nie istnieje. Uruchom najpierw: make ingest")
