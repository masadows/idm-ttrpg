"""Retrieval: zapytanie → embedding → top-k chunków z Qdranta.

Techniki poprawy retrievalu są włączane przełącznikami (`RETRIEVAL_*` w `.env` albo flagi CLI
`--hybrid`, `--rerank`, `--rewrite`, `--filter`) i składane w `retrieve()`, w kolejności:

    rewrite → wyszukiwanie (dense albo hybrid) → filtr (w zapytaniu do Qdranta) → rerank
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from qdrant_client import models

from rag.config import Settings
from rag.embeddings import embed_query, embed_sparse_query
from rag.store import get_client, search, search_hybrid


@dataclass
class Hit:
    """Wynik retrievalu: chunk z metadanymi i score.

    Score zależy od techniki retrievalu:
    dense - cosine similarity,
    hybrid - wynik fuzji RRF (suma 1 / (stała + pozycja) z obu list, porównywalny tylko w obrębie zapytania)."""

    text: str
    score: float
    metadata: dict[str, Any]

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


# Techniki w kolejności składania w `retrieve()`.
# TECHNIQUES = ("rewrite", "hybrid", "filter", "rerank")
TECHNIQUES = ("rewrite", "hybrid", "rerank")


def enable_techniques(settings: Settings) -> list[str]:
    """Zraca włączone techniki retrievalu lub pustą listę dla wyniku bazowego (dense)."""
    return [t for t in TECHNIQUES if getattr(settings, f"retrieval_{t}")]


def describe_retrieval(settings: Settings) -> str:
    """Opis konfiguracji retrievalu do terminala."""
    names = {
        "hybrid": "hybrid (dense + BM25, RRF)",
        "rerank": f"rerank (top-{settings.rerank_candidates})",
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
    """Zwraca top-k chunków dla zapytania."""
    k = k or settings.top_k
    collection = collection or settings.collection

    if settings.retrieval_rewrite:
        query = rewrite_query(query, settings)

    query_filter = build_filter(filters)

    limit = max(k, settings.rerank_candidates) if settings.retrieval_rerank else k
    if settings.retrieval_hybrid:
        hits = hybrid_search(query, settings, limit, collection, query_filter)
    else:
        hits = dense_search(query, settings, limit, collection, query_filter)
    _check_embed_model(hits, settings)

    if settings.retrieval_rerank:
        hits = rerank(query, hits, k)
    return hits


def dense_search(
    query: str,
    settings: Settings,
    k: int,
    collection: str,
    query_filter: models.Filter | None = None,
) -> list[Hit]:
    """Wynik bazowy: embedding zapytania → wyszukiwanie dense w Qdrant → top-k chunków."""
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
    """Hybrid search = dense (embeddingi) + sparse (BM25), fuzja RRF.

    Dlaczego: embeddingi gubią dokładne dopasowania (numery paragrafów, nazwy własne, skróty),
    a BM25 (bag of words) radzi sobie z nimi świetnie.
    Każda metoda zwraca `RERANK_CANDIDATES` kandydatów, a fuzja RRF łączy obie listy po pozycjach.
    """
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


def to_hits(points: list[models.ScoredPoint]) -> list[Hit]:
    """Konwertuje wynik Qdranta na listę `Hit` (tekst, score, metadane)."""
    hits = []
    for p in points:
        payload = dict(p.payload or {})
        hits.append(Hit(text=payload.pop("text", ""), score=p.score, metadata=payload))
    return hits


def _check_embed_model(hits: list[Hit], settings: Settings) -> None:
    """Wektory w kolekcji muszą pochodzić z TEGO SAMEGO modelu co embedding zapytania."""
    indexed_with = hits[0].metadata.get("embed_model") if hits else None
    if indexed_with and indexed_with != settings.embed_model:
        raise RuntimeError(
            f"Kolekcja zindeksowana modelem {indexed_with!r}, a EMBED_MODEL={settings.embed_model!r}. "
            "Embeddingi z różnych modeli są nieporównywalne – uruchom: make ingest ARGS=--recreate"
        )


def build_filter(filters: dict[str, Any] | None) -> models.Filter | None:
    """Zamienia słownik `{pole: wartość}` na filtr Qdranta (metadata filtering).

    Zaimplementowany jest tylko najprostszy przypadek: równość dla pól tekstowych.

    TODO(metadata-filtering):
    - listy wartości → `models.MatchAny(any=[...])`;
    - zakresy (np. strony, daty) → `models.FieldCondition(key=..., range=models.Range(gte=...))`;
    - flaga `--filter pole=wartość` w `cli.py` (komenda `ask`) przekazywana do `retrieve()`;
    - indeks payloadu dla nowych pól w `store.ensure_collection` (szybsze filtrowanie).
    Jak sprawdzić: `make ask Q="..." ARGS="--filter system=D&D 5e"` – wszystkie źródła
    w odpowiedzi muszą pochodzić z wybranego systemu.
    """
    if not filters:
        return None
    return models.Filter(
        must=[
            models.FieldCondition(key=key, match=models.MatchValue(value=value))
            for key, value in filters.items()
        ]
    )


# =============================================================================== TODO


def rerank(query: str, hits: list[Hit], k: int) -> list[Hit]:
    """TODO(reranking): przesortuj kandydatów cross-encoderem `BAAI/bge-reranker-v2-m3`.

    Dlaczego: bi-encoder (embedding) koduje pytanie i chunk osobno; cross-encoder czyta je
    RAZEM, więc ocenia trafność dokładniej – ale jest wolny, dlatego stosujemy go tylko do
    top-N (np. 20) kandydatów z retrievalu.

    Co zrobić:
    1. Wybierz backend: `fastembed.rerank.cross_encoder.TextCrossEncoder` (jeśli wspiera
       ten model w Twojej wersji) albo `sentence-transformers` `CrossEncoder(...)` (cięższy, torch).
    2. Policz `scores = model.rerank(query, [h.text for h in hits])`.
    3. Zwróć `k` hitów o najwyższym score (nadpisz `Hit.score`).
    4. W `retrieve()` pobieraj `k * 4` kandydatów i wywołuj `rerank`.
    Jak sprawdzić: MRR w `make eval` powinien wzrosnąć; zmierz też narzut czasowy.
    """
    raise NotImplementedError("TODO(reranking): zobacz docstring rerank()")


def rewrite_query(query: str, settings: Settings) -> str:
    """TODO(query-rewriting): przepisz pytanie użytkownika na lepsze zapytanie do retrievalu.

    Dlaczego: pytania bywają potoczne, wieloczęściowe lub zależne od kontekstu rozmowy
    („a jak to wygląda na studiach II stopnia?”). Embedding takiego pytania słabo trafia.

    Co zrobić (wybierz wariant):
    - rewrite: poproś LLM (`llm.llm_client`, temperature=0) o jedno zwięzłe zapytanie
      w języku dokumentów, bez grzeczności i dygresji;
    - multi-query: wygeneruj 3 warianty, zrób retrieval dla każdego i połącz wyniki (RRF);
    - HyDE: wygeneruj hipotetyczną odpowiedź i zrób embedding JEJ zamiast pytania.
    Jak sprawdzić: `make eval`; zwróć uwagę na pytania wymagające połączenia kilku źródeł.
    """
    raise NotImplementedError("TODO(query-rewriting): zobacz docstring rewrite_query()")
