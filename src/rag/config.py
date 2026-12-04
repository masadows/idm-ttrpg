"""Konfiguracja projektu wczytywana z pliku `.env` i zmiennych środowiskowych.

Cała konfiguracja jest w jednym miejscu, żeby było jasne, co można zmienić bez dotykania kodu.
Przełączenie z lokalnej Ollamy na Gemini API to wyłącznie zmiana `.env`
(obie usługi mają API zgodne z OpenAI).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import urlparse

from dotenv import load_dotenv

STRUCTURED_OUTPUT_MODES = ("auto", "native", "tool", "prompt")
CHUNKING_STRATEGIES = ("fixed", "recursive", "structure")
BM25_MODEL = "Qdrant/bm25"


def _env(name: str, default: str) -> str:
    """Zwraca zmienną środowiskową albo wartość domyślną (pusty string traktujemy jak brak)."""
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _env_bool(name: str, default: bool = False) -> bool:
    """Przełącznik z `.env`: true/false."""
    value = _env(name, str(default)).strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"Dla zmiennej {name}={value!r} dozwolone są tylko: true/false, yes/no, on/off, 1/0"
    )


@dataclass(frozen=True)
class Settings:
    """Wszystkie ustawienia projektu. Nazwy pól odpowiadają zmiennym w `.env`."""

    # --- LLM (chat completions) ---
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    # "none" wyłącza tryb thinking w qwen3.5 (w Ollamie: ~100x krótszy czas odpowiedzi).
    # Pusty string = nie wysyłaj parametru (np. gdy provider go nie obsługuje).
    llm_reasoning_effort: str
    llm_temperature: float

    # --- Embedding ---
    embed_base_url: str
    embed_api_key: str
    embed_model: str
    # Instrukcja doklejana do zapytań (nie do dokumentów) – qwen3-embedding jest trenowany
    # asymetrycznie. Pusty string = brak instrukcji (np. dla modeli Gemini).
    embed_query_instruction: str

    # --- Dane ---
    data_dir: str

    # --- Vector store ---
    qdrant_url: str
    collection: str

    # --- RAG ---
    top_k: int
    chunking: str
    chunk_size: int
    chunk_overlap: int
    structured_output: str

    # --- Techniki retrievalu ---
    retrieval_hybrid: bool = False  # dense + BM25, fuzja RRF
    retrieval_rerank: bool = False  # cross-encoder na kandydatach (TODO)
    retrieval_rewrite: bool = False  # przepisywanie zapytania przez LLM (TODO)
    # retrieval_filter: bool = False # filtrowanie po metadanych (TODO)
    # Liczba kandydatów: limit każdego prefetchu w hybrid search i wejściu rerankera.
    rerank_candidates: int = 20

    def validate(self) -> None:
        """Sprawdza wartości, które łatwo wpisać błędnie, i rzuca czytelny błąd."""
        if self.structured_output not in STRUCTURED_OUTPUT_MODES:
            raise ValueError(
                f"STRUCTURED_OUTPUT={self.structured_output!r}; dozwolone: {STRUCTURED_OUTPUT_MODES}"
            )
        if self.chunking not in CHUNKING_STRATEGIES:
            raise ValueError(f"CHUNKING={self.chunking!r}; dozwolone: {CHUNKING_STRATEGIES}")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP musi być mniejszy niż CHUNK_SIZE")
        if self.rerank_candidates < 1:
            raise ValueError("RERANK_CANDIDATES musi być liczbą dodatnią")

    @property
    def is_local_ollama(self) -> bool:
        """Czy LLM działa lokalnie (wtedy `make check` sprawdza też Ollamę i pobrane modele)."""
        host = urlparse(self.llm_base_url).hostname
        return host in ("localhost", "127.0.0.1")


def parse_filters(text: str) -> dict[str, str]:
    """„system=D&D 5e,role=gm” → {"system": "D&D 5e", "role": "gm"}."""
    filters: dict[str, str] = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        key, sep, value = part.partition("=")
        if not sep:
            raise ValueError(f"Filtr {part!r} musi mieć postać pole=wartość")
        filters[key.strip()] = value.strip()
    return filters


def load_settings(env_file: str | None = ".env") -> Settings:
    """Wczytuje `.env` (jeśli istnieje) i buduje obiekt `Settings`.

    Zmienne ustawione w powłoce mają pierwszeństwo przed `.env`
    (np. `LLM_MODEL=qwen3.5:9b make ask Q="..."`).
    """
    if env_file:
        load_dotenv(env_file, override=False)

    llm_base_url = _env("LLM_BASE_URL", "http://localhost:11434/v1")
    llm_api_key = _env("LLM_API_KEY", "ollama")
    settings = Settings(
        llm_base_url=llm_base_url,
        llm_api_key=llm_api_key,
        llm_model=_env("LLM_MODEL", "qwen3.5:4b"),
        llm_reasoning_effort=os.getenv("LLM_REASONING_EFFORT", "none"),
        llm_temperature=float(_env("LLM_TEMPERATURE", "0")),
        embed_base_url=_env("EMBED_BASE_URL", llm_base_url),
        embed_api_key=_env("EMBED_API_KEY", llm_api_key),
        embed_model=_env("EMBED_MODEL", "qwen3-embedding:0.6b"),
        embed_query_instruction=os.getenv(
            "EMBED_QUERY_INSTRUCTION",
            "Given a question about tabletop role-playing game rules, "
            "retrieve passages from the rulebooks that answer it",
        ),
        data_dir=_env("DATA_DIR", "data/raw"),
        qdrant_url=_env("QDRANT_URL", "http://localhost:6333"),
        collection=_env("COLLECTION", "rpg_structure"),
        top_k=int(_env("TOP_K", "5")),
        chunking=_env("CHUNKING", "structure"),
        chunk_size=int(_env("CHUNK_SIZE", "800")),
        chunk_overlap=int(_env("CHUNK_OVERLAP", "120")),
        structured_output=_env("STRUCTURED_OUTPUT", "auto"),
        retrieval_hybrid=_env_bool("RETRIEVAL_HYBRID", False),
        retrieval_rerank=_env_bool("RETRIEVAL_RERANK", False),
        retrieval_rewrite=_env_bool("RETRIEVAL_REWRITE", False),
        # retrieval_filter=_env_bool("RETRIEVAL_FILTER", False),
        rerank_candidates=int(_env("RERANK_CANDIDATES", "20")),
    )
    settings.validate()
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Ustawienia wczytane raz na proces (wygodne w CLI)."""
    return load_settings()
