import pytest

from rag.config import load_settings, parse_filters


def test_defaults(monkeypatch):
    for var in ("LLM_MODEL", "EMBED_BASE_URL", "LLM_BASE_URL", "STRUCTURED_OUTPUT"):
        monkeypatch.delenv(var, raising=False)
    s = load_settings(env_file=None)
    assert s.llm_model == "qwen3.5:4b"
    assert s.embed_base_url == s.llm_base_url  # embeddingi domyślnie z tego samego serwera
    assert s.is_local_ollama


def test_invalid_structured_mode(monkeypatch):
    monkeypatch.setenv("STRUCTURED_OUTPUT", "magic")
    with pytest.raises(ValueError, match="STRUCTURED_OUTPUT"):
        load_settings(env_file=None)


def test_parse_filters_empty_and_multiple():
    assert parse_filters("") == {}
    assert parse_filters(" , ") == {}
    assert parse_filters("system=D&D 5e, role=gm") == {
        "system": "D&D 5e",
        "role": "gm",
    }


def test_parse_filters_lists_and_ranges():
    assert parse_filters("system=D&D 5e|Mythras") == {"system": ["D&D 5e", "Mythras"]}
    assert parse_filters("page>=3,page<=5") == {"page": {"gte": 3, "lte": 5}}
    assert parse_filters("valid_from<=2026-10-01") == {"valid_from": {"lte": "2026-10-01"}}


def test_parse_filters_rejects_missing_equals():
    with pytest.raises(ValueError, match="pole=wartość"):
        parse_filters("system")
