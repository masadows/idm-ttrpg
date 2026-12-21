"""Lista narzędzi agenta zależy od WEB_SEARCH_ENABLED – atrapa klienta OpenAI (bez sieci)."""

from dataclasses import replace
from types import SimpleNamespace

from rag import agent
from rag.config import load_settings


class FakeClient:
    """Atrapa klienta: pierwsza odpowiedź to zwykły tekst, bez wywołań narzędzi."""

    def __init__(self) -> None:
        self.kwargs: dict = {}
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.kwargs = kwargs
        message = SimpleNamespace(content="Odpowiedź z podręczników.", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _run(settings, monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(agent, "llm_client", lambda _: client)
    assert agent.run_agent("Jaki zasięg ma Fireball?", settings) == "Odpowiedź z podręczników."
    names = [tool["function"]["name"] for tool in client.kwargs["tools"]]
    system_prompt = client.kwargs["messages"][0]["content"]
    return names, system_prompt


def test_agent_has_web_tools_when_enabled(monkeypatch):
    settings = replace(load_settings(env_file=None), web_search_enabled=True)
    names, system_prompt = _run(settings, monkeypatch)
    assert names == ["search_docs", "search_web", "read_web_page"]
    assert "search_web" in system_prompt
    assert "reddit.com/r/DnD" in system_prompt


def test_agent_stays_offline_when_web_disabled(monkeypatch):
    settings = replace(load_settings(env_file=None), web_search_enabled=False)
    names, system_prompt = _run(settings, monkeypatch)
    assert names == ["search_docs"]
    assert "read_web_page" not in system_prompt
