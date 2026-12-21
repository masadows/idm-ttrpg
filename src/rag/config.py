"""Konfiguracja projektu wczytywana z pliku `.env` i zmiennych środowiskowych.

Cała konfiguracja jest w jednym miejscu, żeby było jasne, co można zmienić bez dotykania kodu.
Przełączenie z lokalnej Ollamy na Gemini API to wyłącznie zmiana `.env`
(obie usługi mają API zgodne z OpenAI).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any
from urllib.parse import urlparse

from dotenv import load_dotenv

STRUCTURED_OUTPUT_MODES = ("auto", "native", "tool", "prompt")
CHUNKING_STRATEGIES = ("fixed", "recursive", "structure")
BM25_MODEL = "Qdrant/bm25"

# Wyszukiwanie w internecie dla agenta. Żaden z tych endpointów nie wymaga klucza API.
WEB_SEARCH_URL = "https://html.duckduckgo.com/html/"
WEB_SEARCH_FALLBACK_URL = "https://www.bing.com/search"
STACKEXCHANGE_SEARCH_URL = "https://api.stackexchange.com/2.3/search/advanced"
PULLPUSH_SEARCH_URL = "https://api.pullpush.io/reddit/search/submission/"
WEB_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) idm-ttrpg-agent/0.1"

# Strony RPG dostępne jako filtr `site:` w narzędziu `search_web`.
# Klucz jest krótką nazwą dla modelu, wartość to (domena, opis dla promptu).
RPG_SITES: dict[str, tuple[str, str]] = {
    "stackexchange": (
        "rpg.stackexchange.com",
        "RPG Stack Exchange – pytania i odpowiedzi o zasadach",
    ),
    "reddit": ("reddit.com/r/DnD", "Reddit r/DnD – opinie i doświadczenia graczy"),
    "dndbeyond": ("dndbeyond.com", "D&D Beyond – karty zaklęć/potworów i errata"),
    "forgottenrealms": ("forgottenrealms.fandom.com", "Forgotten Realms Wiki – lore i tło świata"),
    "sw5e": ("sw5e.com", "SW5E – podręcznik i moce Mocy"),
    "rpggeek": ("rpggeek.com", "RPGGeek – baza gier, recenzje i wątki"),
    "enworld": ("enworld.org", "EN World – newsy i forum RPG"),
    "rpgnet": ("rpg.net", "RPGnet – forum Tabletop Roleplaying Open"),
    "rpgpub": ("rpgpub.com", "RPG Pub – forum o grach RPG"),
    "giantitp": ("giantitp.com/forums", "Giant in the Playground – forum RPG"),
    "mythras": ("tapatalk.com/groups/designmechanism", "The Design Mechanism – forum Mythras"),
}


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
    retrieval_rerank: bool = False  # cross-encoder na kandydatach
    retrieval_rewrite: bool = False  # przepisywanie zapytania przez LLM
    hybrid_rewrite_mode: int = 1  # 1: hybrid dla obu zapytań; 2: dense oryginału, hybrid rewrite
    retrieval_system_filter: bool = False  # filtr `system` z nazwy systemu w pytaniu
    # Liczba kandydatów: limit każdego prefetchu w hybrid search i wejściu rerankera.
    rerank_candidates: int = 20
    # Cross-encoder FastEmbed (ONNX). Wielojęzyczny, bo pytania są po polsku, a korpus po angielsku.
    rerank_model: str = "fastembed:BAAI/bge-reranker-v2-m3-int8"

    # --- Internet (narzędzia agenta) ---
    web_search_enabled: bool = True  # search_web + read_web_page w `rag agent`
    web_search_max_results: int = 5  # domyślna liczba wyników wyszukiwania
    web_page_max_chars: int = 6000  # limit tekstu zwracanego przez read_web_page
    web_timeout_s: float = 10.0  # timeout pojedynczego żądania HTTP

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
        if self.hybrid_rewrite_mode not in (1, 2):
            raise ValueError("HYBRID_REWRITE_MODE musi mieć wartość 1 albo 2")
        if not self.rerank_model.strip():
            raise ValueError(
                "RERANK_MODEL nie może być pusty (np. fastembed:BAAI/bge-reranker-v2-m3-int8)"
            )
        if not 1 <= self.web_search_max_results <= 10:
            raise ValueError("WEB_SEARCH_MAX_RESULTS musi być liczbą od 1 do 10")
        if self.web_page_max_chars < 500:
            raise ValueError("WEB_PAGE_MAX_CHARS musi być liczbą co najmniej 500")
        if self.web_timeout_s <= 0:
            raise ValueError("WEB_TIMEOUT_S musi być liczbą dodatnią")

    @property
    def is_local_ollama(self) -> bool:
        """Czy LLM działa lokalnie (wtedy `make check` sprawdza też Ollamę i pobrane modele)."""
        host = urlparse(self.llm_base_url).hostname
        return host in ("localhost", "127.0.0.1")


_FILTER_RE = re.compile(r"^\s*([\w.]+)\s*(>=|<=|=|>|<)\s*(.+?)\s*$")
_RANGE_OPS = {">=": "gte", "<=": "lte", ">": "gt", "<": "lt"}


def parse_filters(text: str) -> dict[str, Any]:
    """Filtry z CLI (`--filter`, oddzielone przecinkami) → słownik dla `retrieve.build_filter`.

    - `system=D&D 5e` -> {"system": "D&D 5e"},
    - `system=D&D 5e|Mythras` -> {"system": ["D&D 5e", "Mythras"]}),
    - `page>=3,page<=5` -> {"page": {"gte": 3, "lte": 5}}.
    """
    filters: dict[str, Any] = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        match = _FILTER_RE.match(part)
        if not match:
            raise ValueError(
                f"Filtr {part!r} musi mieć postać pole=wartość, pole=a|b albo pole>=wartość"
            )
        key, op, value = match.groups()
        if op == "=":
            values = [v.strip() for v in value.split("|")]
            filters[key] = values if len(values) > 1 else values[0]
        else:
            bound: Any = int(value) if value.isdigit() else value
            filters.setdefault(key, {})[_RANGE_OPS[op]] = bound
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
        hybrid_rewrite_mode=int(_env("HYBRID_REWRITE_MODE", "1")),
        retrieval_system_filter=_env_bool("RETRIEVAL_SYSTEM_FILTER", False),
        rerank_candidates=int(_env("RERANK_CANDIDATES", "20")),
        rerank_model=_env("RERANK_MODEL", "fastembed:BAAI/bge-reranker-v2-m3-int8"),
        web_search_enabled=_env_bool("WEB_SEARCH_ENABLED", True),
        web_search_max_results=int(_env("WEB_SEARCH_MAX_RESULTS", "5")),
        web_page_max_chars=int(_env("WEB_PAGE_MAX_CHARS", "6000")),
        web_timeout_s=float(_env("WEB_TIMEOUT_S", "10")),
    )
    settings.validate()
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Ustawienia wczytane raz na proces (wygodne w CLI)."""
    return load_settings()
