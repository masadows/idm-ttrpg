"""Testy formatu złotych zbiorów – bez sieci i bez Qdranta."""

from pathlib import Path

import pytest

from rag.eval import load_golden

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["golden_sample.jsonl", "golden_rpg.jsonl"])
def test_golden_jsonl_parses_and_has_section_ids(name: str) -> None:
    items = load_golden(ROOT / "eval" / name)
    assert items
    assert len({item.id for item in items}) == len(items)
    for item in items:
        assert item.question.strip()
        assert item.answer.strip()
        if item.source_ids:
            assert item.section_ids, f"{item.id}: brak section_ids dla pytania z odpowiedzią"


def test_rpg_golden_covers_all_books() -> None:
    items = load_golden(ROOT / "eval" / "golden_rpg.jsonl")
    books = {source_id.split("#", 1)[0] for item in items for source_id in item.source_ids}
    assert {
        "PlayerDnDBasicRules.pdf",
        "DMBasicRulesv.pdf",
        "Mythras - 2E (v3.1).pdf",
        "SW5e - Player's Handbook.pdf",
    } <= books


def test_rpg_golden_has_quotes_for_expected_sources_and_review_notes() -> None:
    """Audyt: każde oczekiwane źródło ma cytat, a oznaczone pytania – notatkę dla recenzenta."""
    items = load_golden(ROOT / "eval" / "golden_rpg.jsonl")
    for item in items:
        quotes = item.extra.get("quotes", {})
        for source_id in item.source_ids:
            assert quotes.get(source_id), f"{item.id}: brak cytatu dla {source_id}"
        if item.needs_review:
            assert item.extra.get("review_note"), f"{item.id}: needs_review bez review_note"
    assert any("cross_system" in item.tags for item in items)
