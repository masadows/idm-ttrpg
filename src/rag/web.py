"""Narzędzia internetowe agenta: wyszukiwanie w sieci i czytanie stron.

- `search_web` – zwraca tytuł, link i krótki opis wyników. Najpierw pyta DuckDuckGo
  (wersja HTML), potem Bing, a dla Reddita i RPG Stack Exchange dodatkowo publiczne API
  (PullPush i Stack Exchange). Parametr `site` zawęża wyniki do strony RPG z rejestru
  `RPG_SITES` (np. Reddit r/DnD, RPG Stack Exchange, EN World).
- `read_web_page` – pobiera publiczną stronę HTML i wyciąga z niej tekst. To best-effort:
  część forów (Cloudflare) blokuje boty i zwróci błąd, wtedy wystarczą opisy z `search_web`.
"""

from __future__ import annotations

import base64
import binascii
import html
import ipaddress
import re
import socket
import time
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlparse

import httpx

from rag.config import (
    PULLPUSH_SEARCH_URL,
    RPG_SITES,
    STACKEXCHANGE_SEARCH_URL,
    WEB_SEARCH_FALLBACK_URL,
    WEB_SEARCH_URL,
    WEB_USER_AGENT,
    Settings,
)

# Po odpowiedzi „anomaly” nie pytamy DuckDuckGo przez kilka minut.
DUCKDUCKGO_COOLDOWN_S = 300
_DUCKDUCKGO_BLOCKED_UNTIL = 0.0

WEB_HEADERS = {
    "User-Agent": WEB_USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9,pl;q=0.8",
}

# Znaczniki, których tekst nie jest treścią strony (menu, skrypty, formularze).
_SKIP_TAGS = {"script", "style", "noscript", "svg", "iframe", "form", "nav", "header", "footer"}
_BLOCK_TAGS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "section", "article"}


@dataclass(frozen=True)
class WebResult:
    """Jeden wynik wyszukiwania: tytuł, adres i krótki opis ze strony."""

    title: str
    url: str
    snippet: str

    def as_text(self, number: int) -> str:
        """Wynik w formacie czytelnym dla modelu (numer, tytuł, URL, opis)."""
        return f"[{number}] {self.title}\n    {self.url}\n    {self.snippet or '(brak opisu)'}"


@dataclass(frozen=True)
class WebPage:
    """Pobrana strona: finalny adres (po przekierowaniach), tytuł i tekst."""

    url: str
    title: str
    text: str


class _DuckDuckGoParser(HTMLParser):
    """Zbiera linki wyników i opisy z HTML DuckDuckGo (klasy `result__a` / `result__snippet`)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.titles: list[list[str]] = []  # [tekst, href]
        self.snippets: list[list[str]] = []
        self._current: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return  # znaczniki wewnątrz <a> (np. <b>) nie przerywają zbierania tekstu
        attributes = dict(attrs)
        classes = (attributes.get("class") or "").split()
        if "result__a" in classes:
            self._current = ["", attributes.get("href") or ""]
            self.titles.append(self._current)
        elif "result__snippet" in classes:
            self._current = ["", attributes.get("href") or ""]
            self.snippets.append(self._current)
        else:
            self._current = None

    def handle_data(self, data: str) -> None:
        if self._current is not None:
            self._current[0] += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "a":
            self._current = None


class _BingParser(HTMLParser):
    """Zbiera wyniki Bing z bloków `li.b_algo` (tytuł z `h2`, opis z pierwszego `p`)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[WebResult] = []
        self._block: dict[str, str] | None = None
        self._li_depth = 0
        self._in_h2 = False
        self._capture: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "li":
            if self._block is None and "b_algo" in (attributes.get("class") or "").split():
                self._block = {"href": "", "title": "", "snippet": ""}
                self._li_depth = 1
            elif self._block is not None:
                self._li_depth += 1
            return
        if self._block is None:
            return
        if tag == "h2":
            self._in_h2 = True
        elif tag == "a" and self._in_h2 and not self._block["href"]:
            self._block["href"] = attributes.get("href") or ""
            self._capture = "title"
        elif tag == "p" and not self._block["snippet"]:
            self._capture = "snippet"

    def handle_data(self, data: str) -> None:
        if self._block is not None and self._capture:
            self._block[self._capture] += data

    def handle_endtag(self, tag: str) -> None:
        if tag in ("a", "p"):
            self._capture = None
        elif tag == "h2":
            self._in_h2 = False
        elif tag == "li" and self._block is not None:
            self._li_depth -= 1
            if self._li_depth == 0:
                self._finish_block()

    def _finish_block(self) -> None:
        block = self._block or {}
        self._block = None
        self._in_h2 = False
        self._capture = None
        url = decode_bing_url(block.get("href", ""))
        title = " ".join(html.unescape(block.get("title", "")).split())
        snippet = " ".join(html.unescape(block.get("snippet", "")).split())
        if title and url.startswith(("http://", "https://")):
            self.results.append(WebResult(title, url, snippet))


class _TextExtractor(HTMLParser):
    """Wyciąga widoczny tekst strony; pomija skrypty, nawigację i formularze."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self._skip_depth = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
        elif tag == "title":
            self._in_title = True
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif self._skip_depth == 0:
            self.parts.append(data)


def decode_duckduckgo_url(href: str) -> str:
    """Zamienia link przekierowujący DuckDuckGo (`/l/?uddg=...`) na docelowy adres."""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if "duckduckgo.com" in parsed.netloc and "uddg" in parse_qs(parsed.query):
        return parse_qs(parsed.query)["uddg"][0]
    return href


def parse_ddg_results(html_text: str) -> list[WebResult]:
    """Parsuje HTML DuckDuckGo na listę wyników (czysty tekst, bez znaczników)."""
    parser = _DuckDuckGoParser()
    parser.feed(html_text)
    results: list[WebResult] = []
    for (title, _), (snippet, href) in zip(parser.titles, parser.snippets, strict=False):
        url = decode_duckduckgo_url(href)
        clean_title = " ".join(html.unescape(title).split())
        clean_snippet = " ".join(html.unescape(snippet).split())
        if clean_title and url.startswith(("http://", "https://")):
            results.append(WebResult(clean_title, url, clean_snippet))
    return results


def decode_bing_url(href: str) -> str:
    """Bing ukrywa adresy wyników w `/ck/a?...&u=a1<base64>` – zwracamy docelowy URL."""
    href = html.unescape(href)
    parsed = urlparse(href)
    if "bing.com" not in parsed.netloc:
        return href
    encoded = parse_qs(parsed.query).get("u", [""])[0]
    if not encoded.startswith("a1"):
        return href
    encoded = encoded[2:]
    encoded += "=" * (-len(encoded) % 4)
    try:
        return base64.urlsafe_b64decode(encoded).decode("utf-8", "replace")
    except (binascii.Error, ValueError):
        return href


def parse_bing_results(html_text: str) -> list[WebResult]:
    """Parsuje HTML Bing na listę wyników."""
    parser = _BingParser()
    parser.feed(html_text)
    return parser.results


def format_results(results: list[WebResult]) -> str:
    """Wyniki wyszukiwania jako tekst dla modelu (albo komunikat o braku wyników)."""
    if not results:
        return "Brak wyników."
    return "\n\n".join(result.as_text(number) for number, result in enumerate(results, 1))


def result_matches_site(url: str, site: str) -> bool:
    """Czy wynik pochodzi ze strony wybranej w parametrze `site` (także ze ścieżki)."""
    domain = site_domain(site)
    host, _, path = domain.partition("/")
    parsed = urlparse(url)
    netloc = parsed.netloc.lower().removeprefix("www.")
    host = host.lower().removeprefix("www.")
    if netloc != host and not netloc.endswith("." + host):
        return False
    return not path or path.lower() in parsed.path.lower()


def site_domain(site: str) -> str:
    """Domena strony RPG z rejestru `RPG_SITES`; nieznany klucz to czytelny błąd."""
    try:
        return RPG_SITES[site][0]
    except KeyError as err:
        allowed = ", ".join(RPG_SITES)
        raise ValueError(
            f"Nieznana strona {site!r} w parametrze site. Dozwolone: {allowed}"
        ) from err


def _duckduckgo_blocked() -> bool:
    """Czy DuckDuckGo niedawno zwrócił stronę „anomaly” (wtedy go pomijamy)."""
    return time.monotonic() < _DUCKDUCKGO_BLOCKED_UNTIL


def _block_duckduckgo() -> None:
    """Zapamiętuje limit DuckDuckGo na `DUCKDUCKGO_COOLDOWN_S` sekund."""
    global _DUCKDUCKGO_BLOCKED_UNTIL
    _DUCKDUCKGO_BLOCKED_UNTIL = time.monotonic() + DUCKDUCKGO_COOLDOWN_S


def _provider_names(site: str | None) -> tuple[str, ...]:
    """Kolejność dostawców: wyszukiwarki, a dla Reddita/Stack Exchange ich API."""
    if site == "stackexchange":
        return ("DuckDuckGo", "Bing", "Stack Exchange")
    if site == "reddit":
        return ("DuckDuckGo", "Bing", "Reddit (PullPush)")
    return ("DuckDuckGo", "Bing")


def search_web(
    query: str,
    settings: Settings,
    site: str | None = None,
    k: int | None = None,
    *,
    client: httpx.Client | None = None,
) -> list[WebResult]:
    """Szuka w internecie; `site` zawęża wyniki do jednej strony RPG.

    Kolejność: DuckDuckGo → Bing → wyspecjalizowane API (Stack Exchange, Reddit/PullPush).
    Gdy DuckDuckGo zwróci limit, przez 5 minut go pomijamy i od razu używamy Bing.

    Args:
        query: pytanie albo fraza do wyszukania.
        settings: ustawienia (`WEB_SEARCH_MAX_RESULTS`, timeout).
        site: klucz z `RPG_SITES`, np. `"reddit"`; `None` = cała sieć.
        k: liczba wyników (1–10); domyślnie `WEB_SEARCH_MAX_RESULTS`.
        client: opcjonalny klient httpx (wstrzykiwany w testach, bez sieci).
    """
    if not query.strip():
        raise ValueError("Zapytanie do internetu nie może być puste")
    if site is not None:
        site_domain(site)  # walidacja przed pierwszym żądaniem HTTP
    limit = max(1, min(int(k or settings.web_search_max_results), 10))
    fetch_limit = limit if site is None else 10
    errors: list[str] = []
    any_provider_answered = False
    for provider in _provider_names(site):
        if provider == "DuckDuckGo" and _duckduckgo_blocked():
            continue
        try:
            results = _run_provider(provider, query, site, settings, fetch_limit, client)
        except (RuntimeError, ValueError) as err:
            errors.append(f"{provider}: {err}")
            continue
        any_provider_answered = True
        if site:
            results = [result for result in results if result_matches_site(result.url, site)]
        if results:
            return results[:limit]
    # Jeden dostawca mógł odpowiedzieć „brak wyników” – to nie jest awaria całej sieci.
    if errors and not any_provider_answered:
        raise RuntimeError(
            "Wyszukiwanie w internecie nie powiodło się ("
            + "; ".join(errors)
            + "). Odczekaj kilka minut albo odpowiadaj z podręczników."
        )
    return []


def _run_provider(
    provider: str,
    query: str,
    site: str | None,
    settings: Settings,
    limit: int,
    client: httpx.Client | None,
) -> list[WebResult]:
    """Wywołuje jednego dostawcę; dostawcy wyszukiwarek dostają zapytanie z `site:`."""
    search_query = f"site:{site_domain(site)} {query}" if site else query
    if provider == "DuckDuckGo":
        return _search_duckduckgo(search_query, settings, limit, client)
    if provider == "Bing":
        return _search_bing(search_query, settings, limit, client)
    if provider == "Stack Exchange":
        return _search_stackexchange(query, settings, limit, client)
    if provider == "Reddit (PullPush)":
        return _search_reddit(query, site, settings, limit, client)
    raise ValueError(f"Nieznany dostawca wyszukiwania: {provider}")


def _search_duckduckgo(
    query: str, settings: Settings, limit: int, client: httpx.Client | None
) -> list[WebResult]:
    """Pierwszy wybór: DuckDuckGo HTML."""
    response = _get(WEB_SEARCH_URL, settings, params={"q": query}, client=client)
    if response.status_code == 202 or "bots use DuckDuckGo" in response.text:
        _block_duckduckgo()
        raise RuntimeError(
            "DuckDuckGo ograniczył wyszukiwanie (wykryto automatyczne zapytania). "
            "Przechodzę do Bing."
        )
    return parse_ddg_results(response.text)[:limit]


def _search_bing(
    query: str, settings: Settings, limit: int, client: httpx.Client | None
) -> list[WebResult]:
    """Fallback: Bing HTML z angielską lokalizacją."""
    response = _get(
        WEB_SEARCH_FALLBACK_URL,
        settings,
        params={"q": query, "setlang": "en", "cc": "us"},
        client=client,
    )
    results = parse_bing_results(response.text)
    if not results and "captcha" in response.text.lower():
        raise RuntimeError("Bing poprosił o captchę – odczekaj kilka minut.")
    return results[:limit]


def _search_stackexchange(
    query: str, settings: Settings, limit: int, client: httpx.Client | None
) -> list[WebResult]:
    """Fallback dla `site=stackexchange`: oficjalne API pytań i odpowiedzi."""
    response = _get(
        STACKEXCHANGE_SEARCH_URL,
        settings,
        params={
            "order": "desc",
            "sort": "relevance",
            "q": query,
            "site": "rpg",
            "pagesize": str(limit),
            "filter": "withbody",
        },
        client=client,
    )
    data = _json(response)
    results: list[WebResult] = []
    for item in data.get("items", [])[:limit]:
        title = _clean(item.get("title", ""))
        snippet = _html_to_text(item.get("body", ""))
        link = str(item.get("link") or "")
        if title and link.startswith(("http://", "https://")):
            results.append(WebResult(title, link, _truncate(snippet, 500)))
    return results


def _search_reddit(
    query: str,
    site: str | None,
    settings: Settings,
    limit: int,
    client: httpx.Client | None,
) -> list[WebResult]:
    """Fallback dla `site=reddit`: archiwum Reddita przez publiczne API PullPush."""
    subreddit = site_domain(site).split("/r/")[-1] if site and "/r/" in site_domain(site) else "DnD"
    response = _get(
        PULLPUSH_SEARCH_URL,
        settings,
        params={
            "title": query,
            "subreddit": subreddit,
            "size": str(limit),
            "sort": "desc",
            "sort_type": "score",
        },
        client=client,
    )
    data = _json(response)
    results: list[WebResult] = []
    for item in data.get("data", [])[:limit]:
        if item.get("over_18"):
            continue
        permalink = str(item.get("permalink") or "")
        url = (
            f"https://www.reddit.com{permalink}"
            if permalink.startswith("/")
            else str(item.get("url") or "")
        )
        title = _clean(item.get("title", ""))
        snippet = _clean(item.get("selftext") or item.get("title") or "")
        if title and url.startswith(("http://", "https://")):
            results.append(WebResult(title, url, _truncate(snippet, 500)))
    return results


def _json(response: httpx.Response) -> dict:
    """JSON z API wyszukiwarki albo czytelny błąd (zamiast surowego wyjątku)."""
    try:
        return response.json()
    except ValueError as err:
        raise RuntimeError("API wyszukiwania nie zwróciło JSON-a.") from err


def _clean(text: object) -> str:
    """Zamienia dowolną wartość na jedną linię tekstu bez nadmiaru spacji."""
    return " ".join(html.unescape(str(text or "")).split())


def _truncate(text: str, limit: int) -> str:
    """Skraca opis wyniku, żeby nie zalewać kontekstu modelu."""
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


def _html_to_text(fragment: str) -> str:
    """Tekst z fragmentu HTML (np. treści pytania z API Stack Exchange)."""
    parser = _TextExtractor()
    parser.feed(fragment)
    return _clean("".join(parser.parts))


def read_web_page(url: str, settings: Settings, *, client: httpx.Client | None = None) -> WebPage:
    """Pobiera publiczną stronę i zwraca jej tytuł oraz tekst (obcięty do limitu z `.env`)."""
    _ensure_public_url(url)
    response = _get(url, settings, client=client)
    content_type = response.headers.get("content-type", "")
    if content_type and not content_type.startswith(
        ("text/html", "text/plain", "application/xhtml")
    ):
        raise ValueError(
            f"Adres {url} zwrócił {content_type!r}. Czytamy tylko strony HTML i tekstowe."
        )
    title, text = extract_page_text(response.text)
    if not text:
        raise RuntimeError(
            f"Strona {url} nie zawiera czytelnego tekstu (np. treść ładuje JavaScript). "
            "Skorzystaj z opisów wyników search_web."
        )
    limit = settings.web_page_max_chars
    if len(text) > limit:
        text = text[:limit].rstrip() + "\n… (obcięto)"
    return WebPage(url=str(response.url), title=title or url, text=text)


def extract_page_text(html_text: str) -> tuple[str, str]:
    """Zwraca (tytuł, tekst) strony HTML bez skryptów, menu i nadmiaru białych znaków."""
    parser = _TextExtractor()
    parser.feed(html_text)
    text = html.unescape("".join(parser.parts))
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return " ".join(html.unescape(parser.title).split()), text.strip()


def _get(
    url: str,
    settings: Settings,
    *,
    params: dict[str, str] | None = None,
    client: httpx.Client | None = None,
) -> httpx.Response:
    """GET z timeoutem i czytelnym błędem; nie zamyka klienta przekazanego w testach."""
    try:
        if client is not None:
            response = client.get(url, params=params, headers=WEB_HEADERS)
        else:
            with httpx.Client(timeout=settings.web_timeout_s, follow_redirects=True) as owned:
                response = owned.get(url, params=params, headers=WEB_HEADERS)
        response.raise_for_status()
        return response
    except httpx.HTTPStatusError as err:
        raise RuntimeError(
            f"Strona {url} zwróciła HTTP {err.response.status_code}. "
            "Wiele forów blokuje automatyczne pobieranie (Cloudflare) – użyj opisów z search_web "
            "albo otwórz stronę ręcznie."
        ) from err
    except httpx.HTTPError as err:
        raise RuntimeError(
            f"Nie udało się pobrać {url} ({err.__class__.__name__}). "
            "Sprawdź połączenie z internetem albo wyłącz internet w agencie: --no-web."
        ) from err


def _ensure_public_url(url: str) -> None:
    """Blokuje adresy lokalne: narzędzie ma czytać tylko publiczne strony internetowe."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(
            f"Adres {url!r} musi zaczynać się od http:// albo https:// i mieć nazwę hosta"
        )
    try:
        addresses = {info[4][0].split("%")[0] for info in socket.getaddrinfo(parsed.hostname, None)}
    except socket.gaierror as err:
        raise RuntimeError(
            f"Nie można rozwiązać adresu {parsed.hostname}. Sprawdź pisownię i połączenie z internetem."
        ) from err
    for address in addresses:
        ip = ipaddress.ip_address(address)
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            raise ValueError(
                f"Adres {parsed.hostname} prowadzi do sieci lokalnej. "
                "read_web_page czyta tylko publiczne strony internetowe."
            )
