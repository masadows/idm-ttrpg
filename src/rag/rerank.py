"""Reranking: cross-encoder ocenia pary (pytanie, chunk) i ustala nową kolejność kandydatów."""

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import lru_cache

log = logging.getLogger(__name__)

FASTEMBED_PREFIX = "fastembed:"

Scorer = Callable[[str, list[str]], list[float]]


@lru_cache(maxsize=2)
def load_reranker(model_name: str) -> Scorer:
    """Ładuje cross-encoder RAZ na proces i zwraca funkcję `(pytanie, teksty) → score'y`.

    `RERANK_MODEL` może mieć prefiks `fastembed:` (czytelnie w `.env.example`), np.
    `fastembed:BAAI/bge-reranker-v2-m3-int8`. Bez prefiksu też zadziała – traktujemy nazwę
    jako model FastEmbed, bo to jedyny wspierany backend.
    """
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    name = model_name.removeprefix(FASTEMBED_PREFIX)
    try:
        encoder = TextCrossEncoder(name)
    except Exception as err:  # noqa: BLE001 – komunikat zależny od wersji FastEmbed
        raise RuntimeError(
            f"Nie udało się załadować rerankera {name!r}: {err}. "
            "Sprawdź RERANK_MODEL (lista modeli: fastembed.rerank.cross_encoder."
            "TextCrossEncoder.list_supported_models()) i połączenie z Hugging Face."
        ) from err
    log.info("reranker %s: FastEmbed (ONNX, CPU)", name)
    return lambda query, texts: [float(score) for score in encoder.rerank(query, texts)]


def score_pairs(model_name: str, query: str, texts: list[str]) -> list[float]:
    """Score trafności każdego tekstu względem pytania (większy = lepszy)."""
    if not texts:
        return []
    return load_reranker(model_name)(query, texts)
