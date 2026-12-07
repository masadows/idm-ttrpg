"""Retrieval: zapytanie → embedding → top-k chunków z Qdranta.

Techniki poprawy retrievalu są włączane przełącznikami (`RETRIEVAL_*` w `.env` albo flagi CLI
`--hybrid`, `--rerank`, `--rewrite`, `--system-filter`, `--filter`) i składane w jednym miejscu –
w `retrieve()`, w kolejności:

    rewrite → wyszukiwanie (dense albo hybrid) → filtr (w zapytaniu do Qdranta) → rerank

Bez przełączników to wynik bazowy: dense top-k.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from qdrant_client import models

from rag.config import Settings
from rag.embeddings import embed_query, embed_sparse_query
from rag.rerank import score_pairs
from rag.rewrite import rewrite_query
from rag.store import get_client, search, search_hybrid
from rag.systems import system_for_question


@dataclass
class Hit:
    """Wynik retrievalu: chunk z metadanymi i score."""

    text: str
    score: float
    metadata: dict[str, Any]
    id: str = ""  # id punktu w Qdrancie

    @property
    def source_ids(self) -> list[str]:
        return list(self.metadata.get("source_ids", []))

    def label(self) -> str:
        """Czytelna etykieta źródła, np. `PHB › Chapter 11: Spells › Fireball, s. 82`."""
        m = self.metadata
        label = str(m.get("doc_label") or m.get("source") or "?")
        for key in ("chapter", "section", "entry"):
            if m.get(key):
                label += f" › {m[key]}"
        page = m.get("page_label") or m.get("page")
        if page:
            label += f", s. {page}"
        return label


# Techniki w kolejności składania w `retrieve()` (nazwa = pole `Settings.retrieval_<nazwa>`).
TECHNIQUES = ("rewrite", "hybrid", "system_filter", "rerank")


def enable_techniques(settings: Settings) -> list[str]:
    """Włączone techniki retrievalu, np. `["hybrid"]`; pusta lista = wynik bazowy (dense)."""
    return [t for t in TECHNIQUES if getattr(settings, f"retrieval_{t}")]


def describe_retrieval(settings: Settings) -> str:
    """Opis konfiguracji retrievalu do terminala."""
    names = {
        "rewrite": "rewrite (LLM; oryginał + przepisane, RRF)",
        "hybrid": "hybrid (dense + BM25, RRF)",
        "system_filter": "filtr systemu (z nazwy systemu w pytaniu)",
        "rerank": f"rerank ({settings.rerank_model}, {settings.rerank_candidates} kandydatów)",
    }
    enabled = enable_techniques(settings)
    if not enabled:
        return "dense (bazowy, bez dodatkowych technik)"
    return " → ".join(names.get(t, t) for t in enabled)


def retrieve(
    query: str,
    settings: Settings,
    k: int | None = None,
    collection: str | None = None,
    filters: dict[str, Any] | None = None,
) -> list[Hit]:
    """Zwraca top-k chunków dla zapytania. Jedyne miejsce, gdzie składamy techniki retrievalu.

    Args:
        filters: filtr metadanych `{pole: wartość}` (np. z `rag ask --filter`), niezależny
            od przełącznika `retrieval_system_filter`.
    """
    k = k or settings.top_k
    collection = collection or settings.collection

    queries = [query]
    if settings.retrieval_rewrite:
        rewritten = rewrite_query(query, settings)
        if rewritten.casefold() != query.casefold():
            queries.append(rewritten)

    query_filter = build_filter(effective_filters(query, settings, filters))

    limit = max(k, settings.rerank_candidates) if settings.retrieval_rerank else k
    per_query = max(limit, settings.rerank_candidates) if len(queries) > 1 else limit
    if (
        settings.retrieval_hybrid
        and settings.retrieval_rewrite
        and settings.hybrid_rewrite_mode == 2
    ):
        searches = [(dense_search, queries[0])]
        if len(queries) > 1:
            searches.append((hybrid_search, queries[1]))
    else:
        search_fn = hybrid_search if settings.retrieval_hybrid else dense_search
        searches = [(search_fn, q) for q in queries]
    results = [
        search_fn(q, settings, per_query, collection, query_filter) for search_fn, q in searches
    ]
    hits = rrf_fuse(results, limit) if len(results) > 1 else results[0]
    _check_embed_model(hits, settings)

    if settings.retrieval_rerank:
        hits = rerank(query, hits, k, settings)
    return hits


RRF_K = 60  # stała z artykułu o RRF (Cormack i in., 2009): tłumi wpływ pierwszych pozycji


def rrf_fuse(result_lists: list[list[Hit]], k: int) -> list[Hit]:
    """Reciprocal Rank Fusion: łączy listy wyników po POZYCJACH, nie po score.

    Chunk dostaje sumę 1 / (RRF_K + pozycja) z każdej listy, na której się pojawił – wysoko na
    obu listach = wysoko w wyniku. Remisy rozstrzygamy deterministycznie po `id` punktu (a gdy
    go brak, po tekście), żeby ten sam eval dawał ten sam MRR między przebiegami.
    """
    scores: dict[str, float] = {}
    first_seen: dict[str, Hit] = {}
    for hits in result_lists:
        for rank, hit in enumerate(hits, start=1):
            key = hit.id or hit.text
            scores[key] = scores.get(key, 0.0) + 1.0 / (RRF_K + rank)
            first_seen.setdefault(key, hit)
    ranked = sorted(first_seen, key=lambda key: (-scores[key], key))
    return [replace(first_seen[key], score=scores[key]) for key in ranked[:k]]


def dense_search(
    query: str,
    settings: Settings,
    k: int,
    collection: str,
    query_filter: models.Filter | None = None,
) -> list[Hit]:
    """Wynik bazowy: embedding zapytania i top-k najbliższych chunków (cosine similarity)."""
    client = get_client(settings.qdrant_url)
    points = search(
        client, collection, embed_query(query, settings), k=k, query_filter=query_filter
    )
    return to_hits(points)


def hybrid_search(
    query: str,
    settings: Settings,
    k: int,
    collection: str,
    query_filter: models.Filter | None = None,
) -> list[Hit]:
    """Hybrid search = dense (embeddingi) + sparse (BM25), fuzja RRF w Qdrant Query API."""
    client = get_client(settings.qdrant_url)
    points = search_hybrid(
        client,
        collection,
        dense=embed_query(query, settings),
        sparse=embed_sparse_query(query),
        k=k,
        candidates=max(k, settings.rerank_candidates),
        query_filter=query_filter,
    )
    return to_hits(points)


def rerank(query: str, hits: list[Hit], k: int, settings: Settings) -> list[Hit]:
    """Reranking: cross-encoder (`RERANK_MODEL`) ocenia pary (pytanie, chunk), zwraca top-k."""
    scores = score_pairs(settings.rerank_model, query, [h.text for h in hits])
    ranked = sorted(zip(scores, hits, strict=True), key=lambda pair: pair[0], reverse=True)
    return [replace(hit, score=score) for score, hit in ranked[:k]]


def to_hits(points: list[models.ScoredPoint]) -> list[Hit]:
    """Punkty z Qdranta → `Hit`."""
    hits = []
    for p in points:
        payload = dict(p.payload or {})
        hits.append(Hit(payload.pop("text", ""), p.score, payload, id=str(p.id)))
    return hits


def _check_embed_model(hits: list[Hit], settings: Settings) -> None:
    """Wektory w kolekcji muszą pochodzić z TEGO SAMEGO modelu co embedding zapytania."""
    indexed_with = hits[0].metadata.get("embed_model") if hits else None
    if indexed_with and indexed_with != settings.embed_model:
        raise RuntimeError(
            f"Kolekcja zindeksowana modelem {indexed_with!r}, a EMBED_MODEL={settings.embed_model!r}. "
            "Embeddingi z różnych modeli są nieporównywalne – uruchom: make ingest ARGS=--recreate"
        )


def effective_filters(
    question: str, settings: Settings, filters: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Filtr metadanych użyty w wyszukiwaniu: ręczny (`--filter`) + filtr systemu.."""
    combined = dict(filters or {})
    if settings.retrieval_system_filter and "system" not in combined:
        if system := system_for_question(question):
            combined["system"] = system
    return combined


def build_filter(filters: dict[str, Any] | None) -> models.Filter | None:
    """Zamienia słownik `{pole: warunek}` na filtr Qdranta (metadata filtering, warunki AND)."""
    if not filters:
        return None
    return models.Filter(must=[field_condition(key, value) for key, value in filters.items()])


def field_condition(key: str, value: Any) -> models.FieldCondition:
    """Jeden warunek filtra Qdranta (patrz `build_filter`)."""
    if isinstance(value, list):
        return models.FieldCondition(key=key, match=models.MatchAny(any=value))
    if isinstance(value, dict):
        if all(isinstance(v, str) for v in value.values()):
            return models.FieldCondition(key=key, range=models.DatetimeRange(**value))
        return models.FieldCondition(key=key, range=models.Range(**value))
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))
