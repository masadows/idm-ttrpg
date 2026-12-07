"""Testy retrievalu i przełączników na Qdrancie `:memory:` (bez sieci)."""

from dataclasses import replace

import pytest
from fastembed.sparse.utils.tokenizer import SimpleTokenizer
from qdrant_client import models

import rag.retrieve as rt
from rag.chunking import Chunk
from rag.cli import build_parser, settings_from_args
from rag.config import Settings, load_settings
from rag.embeddings import BM25_OPTIONS
from rag.store import ensure_collection, get_client, upsert_chunks

# Tekst -> (wektor dense, tokeny BM25, metadane RPG). Dense dopasowuje temat,
# ale BM25 znajduje dokładne oznaczenie kości w statblocku.
DOCS = {
    "Fireball is a 3rd-level evocation spell.": (
        [1.0, 0.0],
        ["fireball", "evocation"],
        {
            "system": "D&D 5e",
            "source_ids": ["test_rpg.pdf#chapter-1-start/spells/fireball"],
        },
    ),
    "Fireball deals fire damage to nearby creatures.": (
        [0.95, 0.05],
        ["fireball", "fire", "damage", "creatures"],
        {
            "system": "D&D 5e",
            "source_ids": ["test_rpg.pdf#chapter-1-start/spells/burning-hands"],
        },
    ),
    "The monster has 8d6 hit points.": (
        [0.0, 1.0],
        ["monster", "8d6", "hit", "points"],
        {
            "system": "Mythras",
            "source_ids": ["test_rpg.pdf#monsters/example"],
        },
    ),
}
VOCAB = {
    token: index
    for index, token in enumerate(
        sorted({token for _, tokens, _ in DOCS.values() for token in tokens})
    )
}


def sparse(tokens: list[str]) -> models.SparseVector:
    """Tworzy maĹ‚y wektor sparse z tokenĂłw przykĹ‚adowego zbioru."""
    ids = sorted({VOCAB[token] for token in tokens if token in VOCAB})
    return models.SparseVector(indices=ids, values=[1.0] * len(ids))


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Przygotowuje maĹ‚Ä… kolekcjÄ™ RPG i atrapy embeddingĂłw."""
    for variable in (
        "RETRIEVAL_HYBRID",
        "RETRIEVAL_RERANK",
        "RETRIEVAL_REWRITE",
        "HYBRID_REWRITE_MODE",
        "RETRIEVAL_SYSTEM_FILTER",
        "RERANK_CANDIDATES",
        "RERANK_MODEL",
    ):
        monkeypatch.delenv(variable, raising=False)

    base_settings = replace(load_settings(env_file=None), qdrant_url=":memory:", top_k=2)
    client = get_client(base_settings.qdrant_url)
    collection = "test_retrieve"
    ensure_collection(client, collection, dim=2, recreate=True)
    chunks = [
        Chunk(
            text,
            {
                "source": "test_rpg.pdf",
                "chunking": "structure",
                "chunk_index": index,
                **metadata,
            },
        )
        for index, (text, (_, _, metadata)) in enumerate(DOCS.items())
    ]
    upsert_chunks(
        client,
        collection,
        chunks,
        [dense for dense, _, _ in DOCS.values()],
        [sparse(tokens) for _, tokens, _ in DOCS.values()],
        embed_model=base_settings.embed_model,
    )
    monkeypatch.setattr(rt, "embed_query", lambda _query, _settings: [1.0, 0.0])
    monkeypatch.setattr(
        rt,
        "embed_sparse_query",
        lambda query: sparse(SimpleTokenizer.tokenize(query)),
    )
    return replace(base_settings, collection=collection)


def test_baseline_without_switches_uses_dense_search(settings: Settings) -> None:
    assert rt.enable_techniques(settings) == []
    hits = rt.retrieve("Fireball 8d6", settings)
    assert [hit.text for hit in hits] == list(DOCS)[:2]
    assert hits[0].score == pytest.approx(1.0)
    assert hits[0].source_ids == DOCS[hits[0].text][2]["source_ids"]


def test_hybrid_search_finds_exact_rule_with_bm25(settings: Settings) -> None:
    hybrid = replace(settings, retrieval_hybrid=True)
    texts = [hit.text for hit in rt.retrieve("Fireball 8d6", hybrid, k=3)]
    assert "The monster has 8d6 hit points." in texts[:2]
    assert rt.describe_retrieval(hybrid).startswith("hybrid")


def test_hybrid_search_applies_metadata_filter(settings: Settings) -> None:
    hybrid = replace(settings, retrieval_hybrid=True)
    hits = rt.retrieve(
        "Fireball 8d6",
        hybrid,
        k=3,
        filters={"system": "D&D 5e"},
    )
    assert len(hits) == 2
    assert all(hit.metadata["system"] == "D&D 5e" for hit in hits)


def test_hybrid_search_requires_bm25_vectors(settings: Settings) -> None:
    client = get_client(settings.qdrant_url)
    client.create_collection(
        "test_old",
        vectors_config={"dense": models.VectorParams(size=2, distance=models.Distance.COSINE)},
    )
    old_collection = replace(settings, collection="test_old", retrieval_hybrid=True)
    with pytest.raises(RuntimeError, match="--recreate"):
        rt.retrieve("Fireball", old_collection)


def test_rerank_reorders_candidates_by_cross_encoder(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Atrapa cross-encodera
    monkeypatch.setattr(
        rt,
        "score_pairs",
        lambda _model, _query, texts: [0.9 if "8d6" in text else 0.1 for text in texts],
    )
    reranked = replace(settings, retrieval_rerank=True)
    hits = rt.retrieve("Fireball 8d6", reranked, k=2)
    assert hits[0].text == "The monster has 8d6 hit points."
    assert hits[0].score == pytest.approx(0.9)
    assert rt.describe_retrieval(reranked).startswith("rerank")


def test_rewrite_searches_original_and_rewritten_query(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rt, "rewrite_query", lambda _query, _settings: "monster 8d6")
    monkeypatch.setattr(
        rt,
        "embed_query",
        lambda query, _settings: [0.0, 1.0] if query == "monster 8d6" else [1.0, 0.0],
    )
    rewritten = replace(settings, retrieval_rewrite=True)
    hits = rt.retrieve("Osmal goĹ›cia kulÄ… ognia", rewritten, k=2)
    assert {hit.text for hit in hits} == {
        "Fireball is a 3rd-level evocation spell.",
        "The monster has 8d6 hit points.",
    }
    assert rt.describe_retrieval(rewritten).startswith("rewrite")


def test_hybrid_rewrite_mode_two_uses_dense_then_hybrid(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, str]] = []

    def fake_search(name: str):
        def search(query, _settings, k, _collection, _query_filter):
            calls.append((name, query))
            return [rt.Hit(f"{name}: {query}", 1.0, {}, id=f"{name}:{query}")]

        return search

    monkeypatch.setattr(rt, "rewrite_query", lambda _query, _settings: "rewritten")
    monkeypatch.setattr(rt, "dense_search", fake_search("dense"))
    monkeypatch.setattr(rt, "hybrid_search", fake_search("hybrid"))
    configured = replace(
        settings, retrieval_rewrite=True, retrieval_hybrid=True, hybrid_rewrite_mode=2
    )

    rt.retrieve("original", configured)

    assert calls == [("dense", "original"), ("hybrid", "rewritten")]


def test_system_filter_applies_only_when_question_names_one_system(settings: Settings) -> None:
    filtered = replace(settings, retrieval_system_filter=True)
    hits = rt.retrieve("Fireball 8d6 w D&D 5e", filtered, k=3)
    assert len(hits) == 2
    assert all(hit.metadata["system"] == "D&D 5e" for hit in hits)

    # Pytanie bez nazwy systemu.
    assert len(rt.retrieve("Fireball 8d6", filtered, k=3)) == 3
    assert len(rt.retrieve("Fireball w D&D 5e i Mythras", filtered, k=3)) == 3


def test_manual_system_filter_has_priority(settings: Settings) -> None:
    filtered = replace(settings, retrieval_system_filter=True)
    hits = rt.retrieve("Fireball 8d6 w D&D 5e", filtered, k=3, filters={"system": "Mythras"})
    assert [hit.metadata["system"] for hit in hits] == ["Mythras"]


def test_build_filter_supports_lists_and_ranges() -> None:
    query_filter = rt.build_filter(
        {"system": ["D&D 5e", "Mythras"], "page": {"gte": 10}, "valid_from": {"lte": "2026-01-01"}}
    )
    assert query_filter is not None
    system, page, valid_from = query_filter.must
    assert isinstance(system.match, models.MatchAny)
    assert system.match.any == ["D&D 5e", "Mythras"]
    assert isinstance(page.range, models.Range) and page.range.gte == 10
    assert isinstance(valid_from.range, models.DatetimeRange)


def test_rrf_fuse_is_deterministic_for_equal_scores() -> None:
    first = [rt.Hit("b", 1.0, {}, id="b"), rt.Hit("a", 1.0, {}, id="a")]
    second = [rt.Hit("a", 1.0, {}, id="a"), rt.Hit("b", 1.0, {}, id="b")]
    fused = rt.rrf_fuse([first, second], k=2)
    assert [hit.id for hit in fused] == ["a", "b"]  # remis rozstrzyga id


def test_retrieval_switches_load_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RETRIEVAL_HYBRID", "true")
    monkeypatch.setenv("RERANK_CANDIDATES", "30")
    settings = load_settings(env_file=None)
    assert settings.retrieval_hybrid
    assert not settings.retrieval_rerank
    assert settings.rerank_candidates == 30

    monkeypatch.setenv("RETRIEVAL_RERANK", "moĹĽe")
    with pytest.raises(ValueError, match="RETRIEVAL_RERANK"):
        load_settings(env_file=None)


def test_cli_retrieval_flags_override_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RETRIEVAL_HYBRID", "true")
    monkeypatch.setattr("rag.cli.get_settings", lambda: load_settings(env_file=None))
    parse = build_parser().parse_args

    assert settings_from_args(parse(["eval"])).retrieval_hybrid
    assert not settings_from_args(parse(["eval", "--no-hybrid"])).retrieval_hybrid
    assert settings_from_args(parse(["agent", "--rerank"])).retrieval_rerank
    assert settings_from_args(parse(["ask", "Fireball", "--rewrite"])).retrieval_rewrite
    assert (
        settings_from_args(parse(["eval", "--hybrid-rewrite-mode", "2"])).hybrid_rewrite_mode == 2
    )
    with pytest.raises(SystemExit):
        parse(["eval", "--hybrid-rewrite-mode", "3"])
    assert parse(["ask", "Fireball", "--filter", "system=D&D 5e"]).filter == ["system=D&D 5e"]


def test_bm25_tokenization_of_rule_text_from_pdf() -> None:
    """Zapis obraĹĽeĹ„ `63 (18d6)` z DMBasicRulesv.pdf zachowuje waĹĽne tokeny."""
    assert SimpleTokenizer.tokenize("63 (18d6) fire damage on a failed save, or") == [
        "63",
        "18d6",
        "fire",
        "damage",
        "on",
        "a",
        "failed",
        "save",
        "or",
    ]
    assert BM25_OPTIONS["disable_stemmer"] is True
