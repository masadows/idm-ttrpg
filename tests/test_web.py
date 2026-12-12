"""Narzędzia internetowe: parsery wyszukiwarek i czytanie stron bez sieci (httpx.MockTransport)."""

import base64
from dataclasses import replace

import httpx
import pytest

from rag import web
from rag.config import load_settings
from rag.web import (
    extract_page_text,
    format_results,
    parse_bing_results,
    parse_ddg_results,
    read_web_page,
    search_web,
    site_domain,
)

DDG_HTML = """
<html><body>
  <div class="result">
    <a rel="nofollow" class="result__a"
       href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.dndbeyond.com%2Fspells%2F2102-fireball&amp;rut=x">
      Fireball - <b>D&amp;D</b> Beyond
    </a>
    <a class="result__snippet"
       href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.dndbeyond.com%2Fspells%2F2102-fireball">
      Learn how to cast <b>fireball</b>, a 3rd-level spell dealing 8d6 fire damage.
    </a>
  </div>
  <div class="result">
    <a class="result__a" href="https://rpg.stackexchange.com/questions/1/fireball">Fireball area</a>
    <a class="result__snippet" href="https://rpg.stackexchange.com/questions/1/fireball">
      The fireball spreads around corners.
    </a>
  </div>
</body></html>
"""

_BING_TARGET = base64.urlsafe_b64encode(b"https://www.dndbeyond.com/spells/2102-fireball").decode()
BING_HTML = f"""
<html><body>
  <ol>
    <li class="b_algo" data-id="1">
      <h2><a href="https://www.bing.com/ck/a?u=a1{_BING_TARGET}&amp;ntb=1">
        Fireball - <strong>D&amp;D</strong> Beyond
      </a></h2>
      <p>Learn how to cast <strong>fireball</strong>, a 3rd-level spell dealing 8d6 fire damage.</p>
    </li>
  </ol>
</body></html>
"""

PAGE_HTML = """
<html>
  <head><title>Fireball</title><script>alert("nie pokazuj")</script></head>
  <body>
    <nav>Menu nawigacji</nav>
    <main>
      <h1>Fireball</h1>
      <p>A target takes <b>8d6</b> fire damage on a failed save.</p>
      <p>Range: 150 feet.</p>
    </main>
  </body>
</html>
"""


@pytest.fixture
def settings(monkeypatch):
    monkeypatch.delenv("WEB_SEARCH_ENABLED", raising=False)
    # Cooldown DuckDuckGo jest globalny – każdy test startuje bez blokady.
    monkeypatch.setattr(web, "_DUCKDUCKGO_BLOCKED_UNTIL", 0.0)
    return load_settings(env_file=None)


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)


def test_parse_ddg_results_pairs_titles_and_snippets():
    results = parse_ddg_results(DDG_HTML)
    assert len(results) == 2
    assert results[0].title == "Fireball - D&D Beyond"
    assert results[0].url == "https://www.dndbeyond.com/spells/2102-fireball"
    assert "8d6 fire damage" in results[0].snippet
    assert results[1].url == "https://rpg.stackexchange.com/questions/1/fireball"


def test_format_results_and_empty():
    assert format_results([]) == "Brak wyników."
    text = format_results(parse_ddg_results(DDG_HTML)[:1])
    assert text.startswith("[1] Fireball")
    assert "dndbeyond.com" in text


def test_site_domain_known_and_unknown():
    assert site_domain("reddit") == "reddit.com/r/DnD"
    with pytest.raises(ValueError, match="Dozwolone"):
        site_domain("nie-ma-takiej")


def test_parse_bing_results_decodes_redirect_and_snippet():
    results = parse_bing_results(BING_HTML)
    assert len(results) == 1
    assert results[0].title == "Fireball - D&D Beyond"
    assert results[0].url == "https://www.dndbeyond.com/spells/2102-fireball"
    assert "8d6 fire damage" in results[0].snippet


def test_search_web_adds_site_filter_and_respects_k(settings):
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200, text=DDG_HTML, headers={"content-type": "text/html; charset=utf-8"}
        )

    results = search_web(
        "fireball 5e", settings, site="stackexchange", k=1, client=_client(handler)
    )
    assert len(results) == 1
    assert results[0].url == "https://rpg.stackexchange.com/questions/1/fireball"
    assert requests[0].url.params["q"] == "site:rpg.stackexchange.com fireball 5e"


def test_search_web_rejects_empty_query(settings):
    with pytest.raises(ValueError, match="nie może być puste"):
        search_web("   ", settings)


def test_search_web_rejects_unknown_site(settings):
    with pytest.raises(ValueError, match="Dozwolone"):
        search_web("fireball", settings, site="nie-ma-takiej")


def test_search_web_falls_back_to_bing_when_duckduckgo_is_rate_limited(settings):
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.host == "html.duckduckgo.com":
            return httpx.Response(
                202,
                text="<html><body>Unfortunately, bots use DuckDuckGo too.</body></html>",
            )
        return httpx.Response(
            200, text=BING_HTML, headers={"content-type": "text/html; charset=utf-8"}
        )

    results = search_web("fireball 5e", settings, k=1, client=_client(handler))
    assert len(results) == 1
    assert results[0].url == "https://www.dndbeyond.com/spells/2102-fireball"
    assert [request.url.host for request in requests] == ["html.duckduckgo.com", "www.bing.com"]
    assert web._duckduckgo_blocked()


def test_search_web_skips_duckduckgo_during_cooldown(settings, monkeypatch):
    monkeypatch.setattr(web, "_DUCKDUCKGO_BLOCKED_UNTIL", float("inf"))
    hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host or "")
        return httpx.Response(
            200, text=BING_HTML, headers={"content-type": "text/html; charset=utf-8"}
        )

    results = search_web("fireball 5e", settings, k=1, client=_client(handler))
    assert len(results) == 1
    assert hosts == ["www.bing.com"]


def test_search_web_returns_empty_when_bing_has_no_results(settings):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "html.duckduckgo.com":
            return httpx.Response(
                202,
                text="<html><body>Unfortunately, bots use DuckDuckGo too.</body></html>",
            )
        return httpx.Response(200, text="<html><body>Brak wyników</body></html>")

    assert search_web("fireball", settings, client=_client(handler)) == []


def test_search_web_reports_rate_limit_when_every_provider_fails(settings):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "html.duckduckgo.com":
            return httpx.Response(
                202,
                text="<html><body>Unfortunately, bots use DuckDuckGo too.</body></html>",
            )
        return httpx.Response(500, text="Błąd Bing")

    with pytest.raises(RuntimeError, match="ograniczył"):
        search_web("fireball", settings, client=_client(handler))


def test_search_web_uses_stackexchange_api_as_last_resort(settings):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.stackexchange.com":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "title": "How does the Fireball spell work?",
                            "link": "https://rpg.stackexchange.com/questions/1/fireball",
                            "body": "<p>It spreads around corners.</p>",
                        }
                    ]
                },
            )
        return httpx.Response(200, text="<html><body>Brak wyników</body></html>")

    results = search_web("fireball", settings, site="stackexchange", k=1, client=_client(handler))
    assert len(results) == 1
    assert results[0].title == "How does the Fireball spell work?"
    assert "spreads around corners" in results[0].snippet


def test_search_web_uses_pullpush_api_as_last_resort(settings):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.pullpush.io":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "title": "Fireball is really big, y'all",
                            "permalink": "/r/DnD/comments/10kqah0/fireball_is_really_big_yall/",
                            "selftext": "In AD&D the spell fills 33k cubic feet.",
                            "over_18": False,
                        },
                        {
                            "title": "Ukryty wynik",
                            "permalink": "/r/DnD/comments/1/nsfw/",
                            "selftext": "Nie pokazuj.",
                            "over_18": True,
                        },
                    ]
                },
            )
        return httpx.Response(200, text="<html><body>Brak wyników</body></html>")

    results = search_web("fireball", settings, site="reddit", k=1, client=_client(handler))
    assert len(results) == 1
    assert results[0].url.startswith("https://www.reddit.com/r/DnD/")
    assert results[0].title == "Fireball is really big, y'all"


def test_extract_page_text_skips_scripts_and_navigation():
    title, text = extract_page_text(PAGE_HTML)
    assert title == "Fireball"
    assert "Menu nawigacji" not in text
    assert "nie pokazuj" not in text
    assert "8d6 fire damage on a failed save." in text
    assert "Range: 150 feet." in text


def test_read_web_page_extracts_text(settings, monkeypatch):
    monkeypatch.setattr(
        web.socket, "getaddrinfo", lambda *args, **kwargs: [(2, 1, 6, "", ("93.184.216.34", 0))]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, text=PAGE_HTML, headers={"content-type": "text/html; charset=utf-8"}
        )

    page = read_web_page("https://example.com/fireball", settings, client=_client(handler))
    assert page.title == "Fireball"
    assert page.url == "https://example.com/fireball"
    assert "8d6" in page.text


def test_read_web_page_truncates_text(settings, monkeypatch):
    monkeypatch.setattr(
        web.socket, "getaddrinfo", lambda *args, **kwargs: [(2, 1, 6, "", ("93.184.216.34", 0))]
    )
    long_page = (
        "<html><head><title>Długo</title></head><body><p>" + ("x" * 900) + "</p></body></html>"
    )
    page = read_web_page(
        "https://example.com/long",
        replace(settings, web_page_max_chars=500),
        client=_client(lambda request: httpx.Response(200, text=long_page)),
    )
    assert page.text.endswith("… (obcięto)")


def test_read_web_page_rejects_private_address(settings):
    with pytest.raises(ValueError, match="sieci lokalnej"):
        read_web_page("http://127.0.0.1:11434/v1", settings)
