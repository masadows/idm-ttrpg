import pytest

from rag.eval import (
    apply_human_grades,
    foreign_at_k,
    recall_at_k,
    reciprocal_rank,
    retrieved_sources,
    summarize_by_tag,
    to_level,
    to_markdown,
)
from rag.retrieve import Hit


def test_recall_at_k():
    retrieved = [["a"], ["b", "c"], ["d"]]
    assert recall_at_k(retrieved, ["a", "d"], k=1) == 0.5
    assert recall_at_k(retrieved, ["a", "d"], k=3) == 1.0
    assert recall_at_k(retrieved, ["c"], k=2) == 1.0


def test_reciprocal_rank():
    retrieved = [["x"], ["y"], ["a"]]
    assert reciprocal_rank(retrieved, ["a"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(retrieved, ["zzz"]) == 0.0
    assert reciprocal_rank(retrieved, ["y", "a"]) == 0.5


def test_to_level_collapses_entry_to_section():
    ids = ["phb.pdf#chapter-1/spells/fireball", "phb.pdf#chapter-1/spells/shield"]
    assert to_level(ids, "section") == ["phb.pdf#chapter-1/spells"]
    assert to_level(ids, "source") == ids


def test_to_level_keeps_page_and_top_level_ids():
    assert to_level(["x.pdf#p3", "x.pdf#chapter-1"], "section") == [
        "x.pdf#p3",
        "x.pdf#chapter-1",
    ]


def test_retrieved_sources_groups_source_ids_per_chunk():
    hits = [
        Hit(
            text="Pierwszy chunk.",
            score=0.8,
            metadata={"source_ids": ["rules.md#combat", "rules.md#chapter"], "chunk_index": 3},
        ),
        Hit(
            text="Drugi chunk.",
            score=0.7,
            metadata={"source_ids": ["rules.md#combat"], "chunk_index": 3},
        ),
        Hit(
            text="Trzeci chunk.",
            score=0.6,
            metadata={"source_ids": ["rules.md#combat"], "chunk_index": 8},
        ),
    ]

    assert retrieved_sources(hits) == [
        {"source_ids": ["rules.md#combat", "rules.md#chapter"], "chunk_index": 3},
        {"source_ids": ["rules.md#combat"], "chunk_index": 8},
    ]


def test_apply_human_grades_adds_review_statistics():
    results = {
        "rows": [
            {"human_label": "correct", "tags": ["dnd", "combat"]},
            {"human_label": "refusal_ok", "tags": ["dnd"]},
            {"human_label": "incorrect", "tags": ["combat"]},
            {"tags": ["dnd"]},
        ],
        "summary": {},
    }

    apply_human_grades(results)

    assert results["summary"]["human_acc"] == pytest.approx(0.6667)
    review = results["summary"]["human_review"]
    assert review["graded"] == 3
    assert review["ungraded"] == 1
    assert review["counts"] == {"correct": 1, "refusal_ok": 1, "incorrect": 1, "refusal_bad": 0}
    assert review["percentages"]["correct"] == pytest.approx(1 / 3, abs=1e-4)
    assert review["percentages"]["refusal_ok"] == pytest.approx(1 / 3, abs=1e-4)
    assert review["percentages"]["incorrect"] == pytest.approx(1 / 3, abs=1e-4)
    assert review["percentages"]["refusal_bad"] == 0.0
    assert "human_acc" not in results["rows"][0]
    assert review["by_tag"]["dnd"]["graded"] == 2
    assert review["by_tag"]["dnd"]["ungraded"] == 1
    assert review["by_tag"]["dnd"]["counts"] == {
        "correct": 1,
        "refusal_ok": 1,
        "incorrect": 0,
        "refusal_bad": 0,
    }
    assert review["by_tag"]["combat"]["counts"]["incorrect"] == 1
    # Pytanie z dwoma tagami liczy się w KAŻDYM z nich (nie tylko w pierwszym).
    assert review["by_tag"]["combat"]["counts"]["correct"] == 1
    assert review["by_tag"]["combat"]["graded"] == 2


def test_markdown_human_acc_column_uses_human_score():
    results = {
        "rows": [{"id": "q1", "question": "Pytanie", "human_score": 1.0}],
        "summary": {"questions": 1, "human_acc": 1.0},
    }

    markdown = to_markdown(results, "Wyniki")

    assert "| id | pytanie | human_score |" in markdown
    assert "human_acc" not in markdown
    assert "| q1 | Pytanie | 1.00 |" in markdown


def test_markdown_contains_manual_review_totals():
    results = {
        "rows": [],
        "summary": {
            "questions": 2,
            "human_acc": 0.5,
            "human_review": {
                "graded": 2,
                "ungraded": 0,
                "human_acc": 0.5,
                "counts": {"correct": 1, "refusal_ok": 0, "incorrect": 1, "refusal_bad": 0},
                "by_tag": {},
            },
        },
    }

    markdown = to_markdown(results, "Wyniki")

    assert "| **suma** | **2** | **0** | **1** | **1** | **0** | **0** | **0.50** |" in markdown


# --------------------------------------------------------------------------- foreign@k, tagi


def test_foreign_at_k_counts_chunks_from_other_files():
    sources = ["PlayerDnDBasicRules.pdf", "SW5e PHB.pdf", "PlayerDnDBasicRules.pdf", "Mythras.pdf"]
    assert foreign_at_k(sources, ["PlayerDnDBasicRules.pdf#ch/spell/fireball"], k=4) == 0.5
    assert foreign_at_k(sources, ["PlayerDnDBasicRules.pdf#x", "Mythras.pdf#y"], k=4) == 0.25
    assert foreign_at_k(sources, ["PlayerDnDBasicRules.pdf#x"], k=1) == 0.0
    assert foreign_at_k([], ["PlayerDnDBasicRules.pdf#x"], k=5) == 0.0


def _row(tags, mrr=None, foreign=None):
    row = {"id": "q", "question": "?", "tags": tags, "ctx_chars": 100}
    if mrr is not None:  # jak w evaluate: metryki retrievalu tylko dla pytań z source_ids
        row |= {"recall@1": mrr, "mrr": mrr, "foreign@5": foreign}
    return row


def test_summarize_by_tag_counts_question_in_every_tag_and_orders_tags():
    rows = [
        _row(["mythras", "cross_system"], mrr=1.0, foreign=0.6),
        _row(["cross_system"], mrr=0.5, foreign=0.2),
        _row(["exact", "dnd"], mrr=0.0, foreign=0.0),
        _row(["cross_system"]),  # pytanie spoza dokumentów: bez recall/MRR
    ]
    by_tag = summarize_by_tag(rows, ks=(1,), top_k=5)

    assert list(by_tag) == ["exact", "cross_system", "dnd", "mythras"]
    version = by_tag["cross_system"]
    assert (version["questions"], version["with_sources"]) == (3, 2)
    assert version["mrr"] == 0.75 and version["foreign@5"] == 0.4
    assert by_tag["mythras"]["mrr"] == 1.0  # to samo pytanie liczy się też w „mythras”
    assert by_tag["exact"]["recall@1"] == 0.0


def test_evaluate_reports_foreign_and_summary_by_tag(monkeypatch):
    from dataclasses import replace

    import rag.eval as ev
    from rag.config import load_settings

    for variable in ("RETRIEVAL_REWRITE", "RETRIEVAL_SYSTEM_FILTER"):
        monkeypatch.delenv(variable, raising=False)

    def fake_retrieve(question, settings, k=None, collection=None, filters=None):
        hits = [
            ("SW5e PHB.pdf", "SW5e PHB.pdf#ch/spell/fireball"),
            ("PlayerDnDBasicRules.pdf", "PlayerDnDBasicRules.pdf#ch/spell/fireball"),
        ]
        return [Hit("t", 0.9, {"source": s, "source_ids": [i]}) for s, i in hits]

    monkeypatch.setattr(ev, "retrieve", fake_retrieve)
    items = [
        ev.GoldItem(
            "v1",
            "Kula ognia?",
            "…",
            ["PlayerDnDBasicRules.pdf#ch/spell/fireball"],
            tags=["cross_system"],
        ),
        ev.GoldItem("o1", "Rektor?", "…", [], tags=["unanswerable"]),
    ]
    results = ev.evaluate(items, replace(load_settings(env_file=None), top_k=2))

    assert results["rows"][0]["foreign@2"] == 0.5 and results["rows"][0]["mrr"] == 0.5
    assert "foreign@2" not in results["rows"][1]
    assert results["summary"]["questions"] == 2 and results["summary"]["foreign@2"] == 0.5
    assert results["summary_by_tag"]["unanswerable"]["with_sources"] == 0
    assert "## Per kategoria" in ev.to_markdown(results, "t")
    # Czas retrievalu mierzony per pytanie także bez --generate.
    assert all(r["retrieval_s"] >= 0 for r in results["rows"])
    assert results["summary"]["retrieval_s"] is not None


def test_load_golden_keeps_unknown_fields_and_filters_tags(tmp_path):
    from rag.eval import filter_by_tags, load_golden

    path = tmp_path / "golden.jsonl"
    path.write_text(
        '{"id": "a", "question": "?", "answer": "!", "source_ids": ["x.pdf#ch/a"],'
        ' "tags": ["exact"], "needs_review": true, "quotes": ["…"], "system": "D&D 5e"}\n\n'
        '{"id": "b", "question": "?", "answer": "!", "source_ids": [], "tags": ["cross_system"]}\n',
        encoding="utf-8",
    )
    a, b = load_golden(path)
    assert a.needs_review is True and b.needs_review is False
    assert a.extra == {"quotes": ["…"], "system": "D&D 5e"} and b.extra == {}

    assert [i.id for i in filter_by_tags([a, b], ["cross_system", "paraphrase"])] == ["b"]
    with pytest.raises(ValueError, match="Dostępne tagi: cross_system, exact"):
        filter_by_tags([a, b], ["neighbors"])
