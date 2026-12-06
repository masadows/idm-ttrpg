"""Ingest: wczytanie plików PDF/MD/TXT → normalizacja → chunking → embedding → Qdrant.

Każdy loader zwraca listę `Block` – fragmentów dokumentu z metadanymi (strona dla PDF,
sekcja dla Markdowna). Chunking dzieli bloki dalej, zachowując ich metadane.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from rag.chunking import Block, Chunk, chunk_blocks
from rag.config import Settings
from rag.embeddings import embed_documents, embed_sparse_documents
from rag.normalize import basic_clean, join_split_words, word_counts
from rag.rpg import Anchor, chunk_rpg, parse_toc, read_outline
from rag.store import ensure_collection, get_client, upsert_chunks

log = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = (".pdf", ".md", ".txt")


# --------------------------------------------------------------------------- loaders


def load_pdf(path: Path) -> list[Block]:
    """Jeden blok na stronę; `page` liczymy od 1 (tak jak w czytniku PDF)."""
    reader = PdfReader(path)
    return [
        Block(text=page.extract_text() or "", metadata={"source": path.name, "page": i})
        for i, page in enumerate(reader.pages, start=1)
    ]


_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


def load_markdown(path: Path) -> list[Block]:
    """Jeden blok na sekcję; `section` = tekst najbliższego nagłówka."""
    text = path.read_text(encoding="utf-8")
    blocks: list[Block] = []
    matches = list(_MD_HEADING.finditer(text))
    if not matches or matches[0].start() > 0:
        intro = text[: matches[0].start()] if matches else text
        if intro.strip():
            blocks.append(Block(intro, {"source": path.name, "section": ""}))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.start() : end]
        blocks.append(Block(body, {"source": path.name, "section": m.group(2)}))
    return blocks


def load_text(path: Path) -> list[Block]:
    """Cały plik TXT jako jeden blok."""
    return [Block(path.read_text(encoding="utf-8"), {"source": path.name})]


def load_file(path: Path) -> list[Block]:
    """Wybiera loader po rozszerzeniu pliku."""
    loaders = {".pdf": load_pdf, ".md": load_markdown, ".txt": load_text}
    return loaders[path.suffix.lower()](path)


MANIFEST_NAME = "manifest.json"
# Pola z manifestu kopiowane do payloadu każdego chunka (np. do metadata filtering).
MANIFEST_FIELDS = ("doc_type", "system", "edition", "role", "language", "version")


def load_manifest(directory: Path) -> dict[str, dict[str, Any]]:
    """`manifest.json` z katalogu (nazwa pliku → wpis); pusty słownik, gdy brak manifestu."""
    path = directory / MANIFEST_NAME
    if not path.exists():
        return {}
    documents = json.loads(path.read_text(encoding="utf-8"))["documents"]
    return {doc["file"]: doc for doc in documents}


def discover_files(paths: list[Path]) -> list[Path]:
    """Rozwija katalogi do listy obsługiwanych plików (rekurencyjnie, posortowane)."""
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix.lower() in SUPPORTED_SUFFIXES)
            for name in load_manifest(p):
                if not (p / name).exists():
                    log.warning(
                        "Pomijam brakujący plik z manifestu: %s "
                        "(wrzuć podręcznik do data/raw albo usuń wpis)",
                        name,
                    )
        elif p.exists():
            files.append(p)
        else:
            log.warning("Pomijam brakujący plik: %s", p)
    return files


# --------------------------------------------------------------------------- pipeline


def source_ids_for(metadata: dict[str, Any]) -> list[str]:
    """Stabilne identyfikatory źródła, NIEZALEŻNE od strategii chunkingu.

    Złoty zbiór (eval/) odwołuje się do nich, więc recall@k można porównywać między
    strategiami chunkingu. Format: `plik.pdf#p3`, `plik.md#Nazwa sekcji`, `plik.txt`.
    Dla podręczników RPG (`doc_type=rpg`) identyfikatory buduje `rpg.py` z outline/TOC:
    `plik.pdf#rozdzial/sekcja/wpisy`.
    """
    source = metadata["source"]
    if "page" in metadata:
        return [f"{source}#p{metadata['page']}"]
    if metadata.get("section"):
        return [f"{source}#{metadata['section']}"]
    return [source]


def normalize_blocks(blocks: list[Block]) -> list[Block]:
    """Normalizuje tekst bloków; słownik do sklejania słów liczymy z całego dokumentu."""
    cleaned = [basic_clean(b.text) for b in blocks]
    vocab: Counter[str] = word_counts("\n".join(cleaned))
    return [
        Block(join_split_words(text, vocab), b.metadata)
        for text, b in zip(cleaned, blocks, strict=True)
        if text
    ]


def document_metadata(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Metadane dokumentu z manifestu: (pola do payloadu, pełny wpis manifestu)."""
    entry = load_manifest(path.parent).get(path.name, {})
    meta: dict[str, Any] = {"source": path.name}
    meta |= {k: entry[k] for k in MANIFEST_FIELDS if k in entry}
    if "label" in entry:
        meta["doc_label"] = entry["label"]
    if "short" in entry:
        meta["short_label"] = entry["short"]
    return meta, entry


def load_document(path: Path, entry: dict[str, Any]) -> list[Block]:
    """Bloki dokumentu; `text_file` z manifestu zastępuje PDF bez warstwy tekstowej."""
    if text_file := entry.get("text_file"):
        text = Path(text_file).read_text(encoding="utf-8")
        return [Block(text, {"source": path.name, "page": 1})]
    return load_file(path)


def entry_anchors_for(entry: dict[str, Any]) -> dict[str, tuple[Anchor, ...]]:
    """`entry_anchors` z manifestu → `ścieżka sekcji → wpisy` dla `rpg.chunk_rpg`.

    Format w manifest.json: `"entry_anchors": {"chapter-2-races": [["Elf", "race"]]}`.
    Nazwy muszą być dokładnie takie jak w tekście podręcznika (wielkość liter bez
    znaczenia) – dzięki nim chunk dostaje `source_ids` typu `plik.pdf#rozdzial/elf`.

    Trzeci element pary to identyfikator wpisu: `["Dwarf Traits", "race", "dwarf"]`
    oznacza, że blok `Dwarf Traits` należy do wpisu `dwarf`, choć jego nagłówek
    stoi w tekście za nagłówkiem `Elf`.
    """
    raw = entry.get("entry_anchors") or {}
    if not isinstance(raw, dict):
        raise ValueError(
            "entry_anchors w manifeście musi być obiektem: sekcja → lista par [tytuł, rodzaj]"
        )
    anchors: dict[str, tuple[Anchor, ...]] = {}
    for section_path, items in raw.items():
        parsed: list[Anchor] = []
        for item in items or []:
            if not isinstance(item, list | tuple) or len(item) not in (2, 3):
                raise ValueError(
                    f"entry_anchors[{section_path}] – element musi być parą [tytuł, rodzaj] "
                    f'lub trójką [tytuł, rodzaj, identyfikator wpisu], np. ["Elf", "race"]'
                )
            parsed.append(
                Anchor(
                    parent=str(section_path),
                    title=str(item[0]),
                    kind=str(item[1]),
                    entry=str(item[2]) if len(item) == 3 else None,
                )
            )
        anchors[str(section_path)] = tuple(parsed)
    return anchors


def chunk_rpg_document(
    path: Path,
    raw_blocks: list[Block],
    meta: dict[str, Any],
    strategy: str,
    settings: Settings,
    anchors: dict[str, tuple[Anchor, ...]] | None = None,
) -> list[Chunk]:
    """Podręcznik RPG: najpierw outline/spis treści, potem normalizacja i chunking."""
    outline = []
    if path.suffix.lower() == ".pdf":
        try:
            outline = read_outline(path)
        except Exception as err:  # noqa: BLE001 – uszkodzony outline nie może blokować ingestu
            log.warning("%s: nie udało się odczytać outline (%s)", path.name, err)
    if not outline:
        outline = parse_toc(raw_blocks)
    blocks = normalize_blocks(raw_blocks)
    return chunk_rpg(
        blocks,
        meta,
        strategy,
        size=settings.chunk_size,
        overlap=settings.chunk_overlap,
        outline=outline,
        anchors=anchors,
    )


def build_chunks(paths: list[Path], settings: Settings, strategy: str | None = None) -> list[Chunk]:
    """Wczytuje pliki i zwraca chunki gotowe do embeddingu (bez wywołań sieciowych)."""
    strategy = strategy or settings.chunking
    chunks: list[Chunk] = []
    for path in discover_files(paths):
        meta, entry = document_metadata(path)
        raw_blocks = load_document(path, entry)
        if meta.get("doc_type") == "rpg":
            file_chunks = chunk_rpg_document(
                path, raw_blocks, meta, strategy, settings, entry_anchors_for(entry)
            )
            blocks_count = len(raw_blocks)
        else:
            blocks = normalize_blocks(raw_blocks)
            if strategy == "structure":
                log.warning(
                    "%s: chunking structure jest tylko dla podręczników RPG "
                    "(doc_type=rpg w manifeście) – używam recursive",
                    path.name,
                )
            for b in blocks:
                b.metadata |= meta | {"source_ids": source_ids_for(b.metadata)}
            file_chunks = chunk_blocks(
                blocks,
                "recursive" if strategy == "structure" else strategy,
                size=settings.chunk_size,
                overlap=settings.chunk_overlap,
            )
            blocks_count = len(blocks)
        log.info(
            "%s: %d bloków → %d chunków (%s)",
            path.name,
            blocks_count,
            len(file_chunks),
            strategy,
        )
        chunks += file_chunks
    return chunks


def ingest(
    paths: list[Path],
    settings: Settings,
    strategy: str | None = None,
    collection: str | None = None,
    recreate: bool = False,
) -> dict[str, Any]:
    """Pełny ingest. Zwraca statystyki (liczba chunków, czasy etapów)."""
    collection = collection or settings.collection
    t0 = time.perf_counter()
    chunks = build_chunks(paths, settings, strategy)
    if not chunks:
        raise RuntimeError(f"Brak dokumentów do zaindeksowania w: {[str(p) for p in paths]}")
    t1 = time.perf_counter()
    vectors = embed_documents([c.text for c in chunks], settings)
    t2 = time.perf_counter()
    sparse_vectors = embed_sparse_documents([c.text for c in chunks])
    t3 = time.perf_counter()
    client = get_client(settings.qdrant_url)
    ensure_collection(client, collection, dim=len(vectors[0]), recreate=recreate)
    upsert_chunks(
        client, collection, chunks, vectors, sparse_vectors, embed_model=settings.embed_model
    )
    t4 = time.perf_counter()
    return {
        "collection": collection,
        "chunks": len(chunks),
        "files": len({c.metadata["source"] for c in chunks}),
        "embed_s": round(t2 - t1, 2),
        "bm25_s": round(t3 - t2, 2),
        "total_s": round(t4 - t0, 2),
    }
