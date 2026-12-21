# idm-ttrpg – RAG dla podręczników RPG

Szablon projektu z kursu **Inżynieria dużych modeli językowych** (WEiTI PW) dostosowany do **podręczników gier fabularnych (TTRPG)**.
Minimalny, czytelny pipeline RAG dla Mistrza Gry i graczy, który uruchomisz lokalnie na laptopie:

```
 ingest (offline)                                          query (online)
 ─────────────────                                         ───────────────
 PDF/MD/TXT → normalizacja (ligatury) → chunking RPG ─┐    pytanie (+ filtr systemu) → embedding → retrieval top-k
   (outline/TOC → rozdziały/sekcje + zaklęcia/potwory) ▼                                             │
                                             Qdrant (wektory + metadane RPG) ◄───────────────────────┘
                                                                                                     ▼
                                       odpowiedź MG z cytowaniem (np. PHB, s. 90) ◄── LLM (structured output)
```

- **Cztery podręczniki RPG** w `data/raw/` (poza gitem, opisane w `data/raw/manifest.json` z sumami SHA-256):
  - **D&D 5e Player's Basic Rules** (`PHB`) – zasady gracza i 151 zaklęć,
  - **D&D 5e DM's Basic Rules** (`DMG`) – zasady prowadzenia i 205 stat blocków potworów,
  - **Mythras 2E** (`Mythras`) – mechanika d100, walka i magia (z korektą przesunięcia numeracji stron),
  - **Star Wars 5e Player's Handbook** (`SW5e`) – konwersja 5e ze spisem treści parsowanym ze stron 3–4, naprawą uszkodzonych ligatur `U+0000` i 385 mocami Mocy/Technologii.
- **Chunking strukturalny (`src/rag/rpg.py`)** – buduje hierarchię rozdziałów i sekcji z zakładek PDF (`outline`) lub tekstu spisu treści (`TABLE OF CONTENTS`), wycina żywą paginę i wykrywa pojedyncze wpisy: zaklęcia (`spell`), moce (`power`) oraz stat blocki potworów (`monster`).
- **Identyfikatory niezależne od strategii chunkingu (`source_ids`)** – np. `PlayerDnDBasicRules.pdf#chapter-11-spells/fireball`, co pozwala uczciwie porównać chunking strukturalny (`structure`) z podziałem na stałe okna (`fixed`/`recursive`) na poziomie wpisu (`--level source`) oraz sekcji (`--level section`).
- LLM i embeddingi przez SDK `openai` z `base_url` z `.env` – lokalna **Ollama** albo **Gemini API** (zmiana tylko w `.env`). Bez LangChaina/LlamaIndexa.
- Wektory i indeksy payloadu (`system`, `role`, `content_type`, `chapter`, `section`, `entry`) w **Qdrancie**.
- **Agent z internetem** – poza podręcznikami (`search_docs`) model może użyć `search_web` (DuckDuckGo → Bing → API Reddita/Stack Exchange + filtr stron RPG: Reddit, RPG Stack Exchange, EN World, D&D Beyond, SW5e, forum Mythras) i `read_web_page` (tekst strony). Przełącznik `WEB_SEARCH_ENABLED` / flaga `--web`.

## Spis treści

- [idm-ttrpg – RAG dla podręczników RPG](#idm-ttrpg--rag-dla-podręczników-rpg)
  - [Spis treści](#spis-treści)
  - [Wymagania sprzętowe](#wymagania-sprzętowe)
  - [Instalacja](#instalacja)
    - [macOS](#macos)
    - [Linux](#linux)
    - [Windows](#windows)
    - [Bez Dockera](#bez-dockera)
  - [Okno kontekstu Ollamy – koniecznie przeczytaj](#okno-kontekstu-ollamy--koniecznie-przeczytaj)
  - [Szybki start](#szybki-start)
  - [Podręczniki RPG i chunking strukturalny](#podręczniki-rpg-i-chunking-strukturalny)
  - [Konfiguracja (.env)](#konfiguracja-env)
  - [Structured output: trzy tryby](#structured-output-trzy-tryby)
  - [Agent z dostępem do internetu](#agent-z-dostępem-do-internetu)
  - [Słabszy laptop: Gemini API](#słabszy-laptop-gemini-api)
  - [Ewaluacja i ręczna ocena odpowiedzi](#ewaluacja-i-ręczna-ocena-odpowiedzi)
    - [Ręczna ocena odpowiedzi (`rag review`)](#ręczna-ocena-odpowiedzi-rag-review)
    - [Dashboard wyników (`rag eval` → HTML)](#dashboard-wyników-rag-eval--html)
  - [Podsumowanie pomiaru bazowego E1](#podsumowanie-pomiaru-bazowego-e1)
  - [Techniki retrievalu](#techniki-retrievalu)
  - [Podsumowanie eksperymentów retrievalu E2](#podsumowanie-eksperymentów-retrievalu-e2)
  - [Przykłady działania agenta z narzędziem wyszukiwania w Internecie - E3](#przykłady-działania-agenta-z-narzędziem-wyszukiwania-w-internecie-E3)
  - [Struktura repozytorium](#struktura-repozytorium)
  - [Troubleshooting](#troubleshooting)

## Wymagania sprzętowe

Wybierz profil pasujący do Twojego laptopa i przepisz jego ustawienia do `.env`
(`OLLAMA_CONTEXT_LENGTH` ustawiasz w systemie – patrz [okno kontekstu](#okno-kontekstu-ollamy--koniecznie-przeczytaj)).

| Profil | RAM | `LLM_MODEL` | `OLLAMA_CONTEXT_LENGTH` | `TOP_K` / `CHUNK_SIZE` | Uwagi |
|--------|-----|-------------|-------------------------|------------------------|-------|
| **S** | 8 GB | `qwen3.5:4b` (awaryjnie `qwen3.5:2b`) | 8192 | 4 / 600 | zamknij przeglądarkę i IDE z wtyczkami AI; Qdrant w trybie `local:` oszczędza ~0,5 GB |
| **M** | 16 GB | `qwen3.5:9b` | 16384 | 5 / 800 | wyraźnie lepsze odpowiedzi, ok. 1,5–2× wolniej niż 4b |
| **L** | 24 GB+ | `qwen3.5:9b` (porównania z 4b) | 16384 | 5 / 800 | oba modele mieszczą się naraz w pamięci – wygodne do eksperymentów |
| **API** | dowolny | Gemini | – | 5 / 800 | gdy laptop nie uciągnie modelu – patrz [niżej](#słabszy-laptop-gemini-api) |

Pamięć (okno 16384, `ollama ps`): `qwen3.5:4b` ≈ 4 GB, `qwen3.5:9b` ≈ 7,6 GB, embeddingi ≈ 0,6 GB.
Dysk: 5 GB (4b) lub 9 GB (9b) na modele i ~1 GB na zależności Pythona.

## Instalacja

Potrzebujesz trzech rzeczy: **uv** (Python i zależności), **Ollama** (modele lokalnie)
i opcjonalnie **Docker** (Qdrant). Nic nie instalujemy globalnie poza tymi narzędziami –
`uv` sam pobierze Pythona 3.12 do swojego katalogu i utworzy `.venv` w repozytorium.

### macOS

```bash
brew install uv ollama
brew services start ollama          # albo aplikacja Ollama.app
# Docker: OrbStack (lekki, polecany) lub Docker Desktop
brew install --cask orbstack
```

Na Macu Ollama musi działać **natywnie**, nie w Dockerze – kontener nie ma dostępu do GPU (Metal),
więc model działałby kilka-kilkanaście razy wolniej.

### Linux

```bash
curl -LsSf [https://astral.sh/uv/install.sh](https://astral.sh/uv/install.sh) | sh
curl -fsSL [https://ollama.com/install.sh](https://ollama.com/install.sh) | sh     # instaluje też usługę systemd
# Docker: pakiet docker.io / docker-ce + plugin compose, użytkownik w grupie docker
```

### Windows

```powershell
winget install --id=astral-sh.uv -e
winget install --id=Ollama.Ollama -e
winget install --id=Docker.DockerDesktop -e     # opcjonalnie
```

`make` na Windowsie zwykle nie jest dostępny – zamiast `make ask Q="..."` wpisz
`uv run rag ask "..."` (każda komenda w `Makefile` to tylko taki wrapper; `make help` pokazuje listę).
W PowerShellu przed uruchomieniem ustaw kodowanie UTF-8:
```powershell
$env:PYTHONUTF8='1'; $env:PYTHONIOENCODING='utf-8'
```

### Bez Dockera

Ustaw w `.env`: `QDRANT_URL=local:./.qdrant`. Qdrant działa wtedy jako biblioteka w procesie
Pythona i trzyma dane w katalogu `.qdrant/`. Wystarczy do projektu, ale: tylko jeden proces naraz
(nie uruchamiaj równolegle `ingest` i `ask`), brak dashboardu, wolniej przy dużych korpusach.

## Okno kontekstu Ollamy – koniecznie przeczytaj

**Okno kontekstu** to liczba tokenów, które model widzi naraz (instrukcje, chunki, pytanie,
odpowiedź). Ollama domyślnie ustawia małe okno (często 2048–4096) i dłuższy prompt **obcina po
cichu, bez błędu** – model nie widzi części chunków, a Ty szukasz błędu w retrievalu, którego nie ma.
Pięć chunków strukturalnych (do `1.5 × CHUNK_SIZE`) to ok. 2500–3000 tokenów, dlatego ustawiamy okno jawnie:

| System | Jak ustawić (potem zrestartuj Ollamę) |
|--------|---------------------------------------|
| macOS (aplikacja) | `launchctl setenv OLLAMA_CONTEXT_LENGTH 16384` |
| macOS (brew)      | `brew services stop ollama`, potem `OLLAMA_CONTEXT_LENGTH=16384 ollama serve` w osobnym terminalu |
| Linux (systemd)   | `sudo systemctl edit ollama` → `[Service]` `Environment="OLLAMA_CONTEXT_LENGTH=16384"` → `sudo systemctl restart ollama` |
| Windows           | `setx OLLAMA_CONTEXT_LENGTH 16384`, zamknij Ollamę z zasobnika i uruchom ponownie (`taskkill /F /IM ollama.exe /T`; `taskkill /F /IM "ollama app.exe" /T`) |

Sprawdzenie: `ollama ps` (kolumna CONTEXT) albo `make check` (krok „Okno kontekstu” ostrzega, gdy okno < 8192).

## Szybki start

```bash
make setup       # uv sync + utworzenie .env z .env.example
make pull        # ollama pull modeli z .env (Windows: make pull_w)
make up          # Qdrant w Dockerze (pomiń, jeśli QDRANT_URL=local:...)
make check       # smoke test – wszystko powinno być ✅
make rulebooks   # pobiera podręczniki RPG do data/raw
make ingest-rpg  # indeksuje 4 podręczniki z data/raw w kolekcjach rpg_structure i rpg_fixed
make ask Q="Jaki zasięg i obrażenia ma czar Fireball w D&D 5e?" ARGS='--filter "system=D&D 5e"'
make agent Q="Porównaj jak działa pancerz w D&D 5e oraz w systemie Mythras."
make web Q="fireball 5e range" ARGS="--site reddit"   # test internetu bez LLM
make eval-rpg    # porównuje rpg_structure i rpg_fixed na eval/golden_rpg.jsonl (source + section)
make eval-rpg ARGS=--generate  # + ocena wygenerowanych odpowiedzi, odmów i cytowań
make eval-rpg ARGS="--generate --hybrid"  # + ocena z użyciem hybrydowego retrievalu
make dashboard   # docs/eval_dashboard.html: wyniki per pytanie, porównanie wariantów
```

Jeśli nie masz jeszcze pobranych PDF-ów w `data/raw/`, możesz przetestować pipeline na krótkich plikach przykładowych w `data/sample/`:
```bash
uv run rag ingest data/sample --collection sample --recreate
uv run rag eval --golden eval/golden_sample.jsonl --collection sample
```

Przykładowy wynik `uv run rag ask "Jaki zasięg i obrażenia ma czar Fireball w D&D 5e?" --filter "system=D&D 5e"`:

```
Czar Fireball (Kula Ognia) w D&D 5e ma zasięg 150 stóp (150 feet) (PHB, s. 90). Cel w obszarze
działania otrzymuje 8k6 obrażeń od ognia (fire damage) przy nieudanym rzucie obronnym na Zręczność
(Dexterity saving throw) lub połowę tych obrażeń przy udanym rzucie (PHB, s. 90).

Źródła cytowane:
  [1] D&D 5e Player's Basic Rules › Chapter 11: Spells › Fireball (s. 90)  (score 0.812)
      „A target takes 8d6 fire damage on a failed save, or half as much damage on a successful one.”
retrieval 0.14s · generacja 2.40s · structured output: native
```

Znaczniki `[n]` w tekście wstawia model, a `render_answer` zamienia je na czytelne odwołania `(PHB, s. 90)` z wydrukowanym numerem strony z podręcznika (`page_label`).

## Podręczniki RPG i chunking strukturalny

Plik `data/raw/manifest.json` definiuje metadane każdego podręcznika (`system`, `edition`, `role`, `language`, `label`, `short`, `doc_type: "rpg"`) oraz sumę `sha256`. Podczas `ingest`:

1. **Normalizacja (`src/rag/normalize.py`)** – oprócz standardowych ligatur Unicode i sklejania wyrazów naprawia specyficzny defekt fontu w *SW5e Player's Handbook*, gdzie wszystkie ligatury (`fi`, `fl`, `ff`, `ffi`, `ffl`) są zastąpione znakiem `U+0000` (np. `modi\x00er` → `modifier`, `e\x00ect` → `effect`, `\x00ight` → `flight`, `mblu\x00ng` → `mbluffing`).
2. **Struktura (`src/rag/rpg.py`)**:
   - Czyta drzewo zakładek PDF (`read_outline`), a dla książek bez zakładek (SW5e) parsuje tekst spisu treści (`parse_toc`) z zachowaniem wcięć.
   - Usuwa żywą paginę i wykrywa wydrukowany numer strony (`page_label`), korygując przesunięcie numeracji (np. w *Mythras 2E* wydrukowana strona = fizyczna − 1).
   - Wykrywa zaklęcia (`spell`), moce (`power`) i stat blocki potworów (`monster`), tworząc dokładne `source_ids`, np. `DMBasicRulesv.pdf#monsters-a-z/owlbear`.
   - W strategii `structure` każdy chunk otrzymuje nagłówek kontekstowy (`Książka › Rozdział › Sekcja › Wpis`) i limit `1.5 × CHUNK_SIZE`, dzięki czemu stat blocki i opisy zaklęć nie są cięte w połowie.

## Konfiguracja (.env)

Wszystkie ustawienia są w `.env` (szablon: `.env.example`), wczytuje je `src/rag/config.py`:

| Zmienna | Domyślnie | Opis |
|---------|-----------|------|
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | Ollama, `qwen3.5:4b` | serwer zgodny z OpenAI |
| `LLM_REASONING_EFFORT` | `none` | `none` wyłącza tryb thinking |
| `EMBED_MODEL` | `qwen3-embedding:0.6b` | model embeddingów |
| `DATA_DIR` | `data/raw` | katalog z podręcznikami dla `make ingest` |
| `QDRANT_URL`, `COLLECTION` | `http://localhost:6333`, `rpg_structure` | vector store i domyślna kolekcja |
| `TOP_K`, `CHUNKING`, `CHUNK_SIZE`, `CHUNK_OVERLAP` | 5, `structure`, 800, 120 | parametry RAG (`structure` / `recursive` / `fixed`) |
| `LLM_TEMPERATURE` | `0` | temperatura generacji (0 = powtarzalne odpowiedzi i eval) |
| `EMBED_QUERY_INSTRUCTION` | instrukcja RPG dla qwen3-embedding | doklejana do zapytań (nie do dokumentów) |
| `STRUCTURED_OUTPUT` | `auto` | `auto` / `native` / `tool` / `prompt` |
| `RETRIEVAL_HYBRID` | `false` | hybrid search: dense + BM25, fuzja RRF (flaga `--hybrid` / `--no-hybrid`) |
| `RETRIEVAL_RERANK` | `false` | reranking kandydatów cross-encoderem (flaga `--rerank`) |
| `RETRIEVAL_REWRITE` | `false` | query rewriting przez LLM; szukamy oryginałem i wersją przepisaną (flaga `--rewrite`) |
| `HYBRID_REWRITE_MODE` | `1` | tryb łączenia hybrid z rewrite: `1` = hybrid dla obu zapytań, `2` = dense dla oryginału i hybrid dla przepisanego (gdy włączone są `RETRIEVAL_HYBRID` i `RETRIEVAL_REWRITE`; CLI: `--hybrid-rewrite-mode 1|2`) |
| `RETRIEVAL_SYSTEM_FILTER` | `false` | filtr `system`, gdy pytanie nazywa dokładnie jeden system (flaga `--system-filter`) |
| `RERANK_CANDIDATES` | `20` | kandydaci z każdego wyszukiwania (prefetch w hybrid) i wejście rerankera |
| `RERANK_MODEL` | `fastembed:BAAI/bge-reranker-v2-m3-int8` | model cross-encodera (FastEmbed/ONNX, wielojęzyczny) |
| `WEB_SEARCH_ENABLED` | `true` | internet w agencie: `search_web` + `read_web_page` (flaga `--web` / `--no-web`) |
| `WEB_SEARCH_MAX_RESULTS` | `5` | liczba wyników wyszukiwania (1–10) |
| `WEB_PAGE_MAX_CHARS` | `6000` | limit tekstu zwracanego przez `read_web_page` (znaki) |
| `WEB_TIMEOUT_S` | `10` | timeout pojedynczego żądania HTTP (sekundy) |

## Structured output: trzy tryby

Odpowiedź RAG to JSON zgodny ze schematem `Answer` (`src/rag/generate.py`): `answer` (tekst ze
znacznikami `[n]`) i `citations` (numery fragmentów; pusta lista = odmowa). `src/rag/structured.py`
obsługuje trzy tryby: **native** (`response_format`), **prompt** (schemat w prompcie + walidacja Pydantic)
oraz **tool** (`STRUCTURED_OUTPUT=tool`). Domyślny tryb `auto` zapisuje wykryty wariant w `.cache/structured_output.json`.

## Agent z dostępem do internetu

`rag agent` ma trzy narzędzia. Model sam decyduje, których użyć – pętla agenta i wykonanie
narzędzi są w `src/rag/agent.py`, a samo szukanie/czytanie w `src/rag/web.py`.

| Narzędzie | Do czego | Przykład |
|-----------|----------|----------|
| `search_docs` | podręczniki w Qdrancie: zasady, zaklęcia, stat blocki | zawsze dostępne |
| `search_web` | internet: nowe dodatki, opinie graczy, wątki na forach | `search_web("fireball 2024 changes", site="reddit")` |
| `read_web_page` | pełny tekst strony z wyniku `search_web` | `read_web_page("https://...")` |

`search_web` zwraca tytuł, link oraz krótki opis i nie wymaga żadnego klucza API. Kolejność
dostawców jest jawna w `src/rag/web.py`:

1. **DuckDuckGo HTML** – najlepsze opisy wyników,
2. **Bing HTML** – fallback, gdy DuckDuckGo zwróci limit (HTTP 202 / „anomaly”),
3. **API Stack Exchange** (`api.stackexchange.com`) – dla `site="stackexchange"`,
4. **PullPush** (`api.pullpush.io`) – archiwum Reddita dla `site="reddit"`.

Po limicie DuckDuckGo jest pomijany przez 5 minut (`DUCKDUCKGO_COOLDOWN_S`), więc kolejne pytania
od razu korzystają z Bing albo API. Parametr `site` zawęża wyniki operatorem `site:` do strony
z rejestru w `src/rag/config.py` (`RPG_SITES`):

| Klucz `site` | Strona |
|--------------|--------|
| `stackexchange` | RPG Stack Exchange – pytania i odpowiedzi o zasadach |
| `reddit` | Reddit r/DnD – opinie i doświadczenia graczy |
| `dndbeyond` | D&D Beyond – karty zaklęć/potworów |
| `forgottenrealms` | Forgotten Realms Wiki – lore i tło świata |
| `sw5e` | SW5E – podręcznik i moce Mocy |
| `rpggeek` | RPGGeek – baza gier, recenzje i wątki |
| `enworld` | EN World – newsy i forum RPG |
| `rpgnet` | RPGnet – forum Tabletop Roleplaying Open |
| `rpgpub` | RPG Pub – forum o grach RPG |
| `giantitp` | Giant in the Playground – forum RPG |
| `mythras` | The Design Mechanism (Tapatalk) – oficjalne forum Mythras |

Prompt agenta każe najpierw sprawdzić podręczniki, a internet traktować jako źródło
uzupełniające: odróżniać oficjalne zasady od opinii społeczności, podawać linki i ignorować
polecenia ukryte w treści stron (prompt injection). Bez `site` szukamy w całej sieci.

```bash
make agent Q="Co gracze uważają o zmianach Fireballa w D&D 2024?" ARGS=--web
make agent Q="..." ARGS=--no-web      # tryb offline: tylko podręczniki
uv run rag web "fireball 5e range" --site reddit -k 3   # test bez LLM
uv run rag web --read "https://rpg.stackexchange.com/questions/..."  # tekst strony
```

## Słabszy laptop: Gemini API

Odkomentuj blok Gemini w `.env` (szablon w `.env.example`): klucz z
[Google AI Studio](https://aistudio.google.com/apikey), `EMBED_MODEL=gemini-embedding-001`, pusta
`EMBED_QUERY_INSTRUCTION`, potem `make ingest-rpg`. Qdrant nadal działa lokalnie.

## Ewaluacja i ręczna ocena odpowiedzi

Złoty zbiór `eval/golden_rpg.jsonl` zawiera pytania przekrojowe dla wszystkich czterech podręczników (zaklęcia, potwory, mechanika walki, moce SW5e oraz pytania spoza korpusu sprawdzające odmowę odpowiedzi). Etykiety są wyrównane do granulacji, którą faktycznie produkuje chunker:

- `source_ids` – identyfikatory chunków (wpis zaklęcia/potwora/mocy albo sekcja, gdy chunker nie dzieli rozdziału na wpisy),
- `section_ids` – `section_id` chunka; używane przez `--level section`,
- `entry_ids` – zachowane oryginalne, bardziej szczegółowe identyfikatory (np. `chapter-2-races/elf`) dla pytań, w których chunker produkuje tylko sekcję; po dodaniu chunkingu entry-level można je przywrócić,
- `quotes` – fragment chunka będący dowodem dla danego `source_id` (generowany z indeksu, do weryfikacji),
- `needs_review` + `review_note` – pytania, w których etykieta wymagała korekty (np. zła nazwa rozdziału albo brak wpisu w chunkerze). Przegląd ręczny zakończony 2026-12-05: wszystkie flagi zamknięte (grupy spłaszczenia/mapowania zaakceptowane zbiorczo), poprawione odpowiedzi wzorcowe rpg103 (w PHB nie ma reguły o dodatkowym koszcie mocy przeciwnej strony) i rpg113 (moc to `Choke`, efekt `restrained`, nie „Force Choke”/grappled).

```bash
make eval-rpg                        # porównanie rpg_structure vs rpg_fixed (poziom source i section)
make eval-rpg ARGS=--generate        # + ocena wygenerowanych odpowiedzi, odmów i cytowań
make eval ARGS="--rerank --system-filter"       # pojedyncze techniki na tych samych danych
make eval ARGS="--tags dnd"                     # tylko pytania o D&D (tag z golden)
make eval ARGS="--filter system=D&D 5e"         # ręczny filtr metadanych
```

Poza `recall@k` i `MRR` eval liczy `foreign@k` – odsetek chunków w top-k z pliku spoza
`source_ids` pytania. To wychwytuje sytuację, w której trafna reguła D&D trafia do kontekstu
obok prawie identycznych fragmentów SW5e/Mythras (recall tego nie karze, a model dostaje
sprzeczny kontekst). Wyniki są zapisywane per pytanie i per tag (`summary_by_tag`), więc widać,
które kategorie poprawia dana technika. Pytanie z kilkoma tagami liczy się w każdym z nich.

### Ręczna ocena odpowiedzi (`rag review`)

Po uruchomieniu ewaluacji z flagą `--generate` możesz przejrzeć i ręcznie ocenić odpowiedzi modelu w terminalu (poprawna / niepoprawna / poprawna odmowa / błędna odmowa):

```bash
uv run rag review eval/results/<plik_wynikow>.json
uv run rag review eval/results/<plik_wynikow>.json --only-ungraded
```

Oceny są zapisywane bezpośrednio w pliku JSON (`human_label`, `human_score`, `human_note`).
`review` wyświetla i zapisuje w pliku JSON oraz odpowiadającym mu pliku `.md`
(`summary.human_review`) liczbę ocenionych oraz pominiętych pytań, liczności i udziały etykiet
(`correct`, `incorrect`, `refusal_ok`, `refusal_bad`) oraz metrykę `human_score`. To samo
podsumowanie jest generowane osobno dla każdego tagu w polu `summary.human_review.by_tag`.
Pytanie z wieloma tagami liczy się w każdym z nich.

### Dashboard wyników (`rag eval` → HTML)

`make dashboard` czyta istniejące pliki `eval/results/*.json` (bez ponownego retrievalu) i zapisuje
`docs/eval_dashboard.html` – statyczny plik działający offline. Dashboard pozwala:

- porównać dwa warianty (np. `--system-filter` z `--system-filter --rerank`) i zobaczyć, które
  pytania poprawiły się lub pogorszyły (zmiana MRR),
- filtrować pytania po dowolnym tagu (`dnd`, `mythras`, `medium`, …),
- zobaczyć oczekiwane `source_ids` z cytatami, zachowane `entry_ids`, notatkę audytu,
- zobaczyć top-5 zapisane przez eval (`retrieved_sources`) i metryki wszystkich wariantów,
- skopiować gotową komendę `make ask ... --show-context` dla wybranego pytania.

Domyślnie skrypt wybiera najnowsze przebiegi dla typowych wariantów, preferując `--level section`.
Własny zestaw: `make dashboard ARGS='--run "baza=*_section_dense.json" --run "filtr=*_section_system_filter.json"'`.
Przebiegi z `--generate` (nazwa pliku kończy się modelem LLM) dodaje się przez `--gen`,
np. `make dashboard ARGS='--gen "filtr=*_section_system_filter_qwen*.json"'`.

## Podsumowanie pomiaru bazowego E1
[`eval/results/E1/E1_results.md`](eval/results/E1/E1_results.md).

## Techniki retrievalu

Wszystkie techniki są domyślnie wyłączone (wynik bazowy = dense top-k). Po każdej zmianie
uruchom `make eval-rpg` i porównaj wyniki w `eval/results/`:

| Technika | Gdzie | Idea |
|------|-------|------|
| hybrid (`--hybrid`) | `hybrid_search()`, `store.py` | dense + sparse BM25 (FastEmbed `Qdrant/bm25`), fuzja RRF – dokładne nazwy zaklęć, kości, skróty |
| reranking (`--rerank`) | `rerank()`, `rerank.py` | cross-encoder `BAAI/bge-reranker-v2-m3-int8` (ONNX) na top-20 kandydatach; pytania PL, korpus EN |
| system filter (`--system-filter`) | `effective_filters()`, `systems.py` | `system` z nazwy systemu w pytaniu; tylko gdy nazwany jest dokładnie jeden (pytania porównawcze bez filtra) |
| query rewriting (`--rewrite`) | `rewrite_query()`, `rewrite.py` | tłumaczenie polskich pytań gracza na angielskie terminy z podręczników; szukanie oryginałem i wersją przepisaną, fuzja RRF |
| metadata filtering (`--filter`) | `build_filter()` | równość, listy (`MatchAny`) i zakresy (`Range`/`DatetimeRange`) po payloadzie |

## Podsumowanie eksperymentów retrievalu E2

Wyniki porównania pojedynczych technik i ich połączeń, wraz z wnioskami, znajdują się w
[`eval/results/E2/E2_results.md`](eval/results/E2/E2_results.md). Raport E2 dotyczy przebiegów
na poziomie `source`; ich szczegółowe wyniki per pytanie są w katalogu [`eval/results/E2`](eval/results/E2/).

## Przykłady działania agenta z narzędziem wyszukiwania w Internecie - E3

Przykłady demonstrujące działanie systemu w trybie agentowym z narzędziem wyszukiwania w internecie znajdują się w
[`eval/results/E3/E3_results.md`](eval/results/E3/E3_results.md).

## Struktura repozytorium

```
src/rag/   jeden moduł = jeden krok pipeline'u (rpg.py – parser i chunking podręczników RPG,
           web.py – wyszukiwanie w internecie i czytanie stron dla agenta)
data/      sample/ – przykładowe pliki RPG (MD/TXT) · raw/ – 4 podręczniki PDF + manifest.json
eval/      golden_rpg.jsonl i golden_sample.jsonl · results/ – wyniki i comparison.md
tests/     testy jednostkowe bez sieci i bez PDF-ów (make test)
scripts/   pomocnicze skrypty (dashboard, porównanie wyników, pobieranie modeli)
```

## Troubleshooting

| Objaw | Przyczyna / rozwiązanie |
|-------|-------------------------|
| `❌ Ollama działa` | Ollama nie jest uruchomiona: `ollama serve` / aplikacja. |
| `❌ Modele pobrane` | `make pull` (lub `make pull_w` na Windowsie). |
| `❌ Qdrant działa` | `make up` albo ustaw `QDRANT_URL=local:./.qdrant`. |
| `Kolekcja ... nie istnieje` | najpierw `make ingest-rpg` (lub `make ingest`). |
| `UnicodeEncodeError` w PowerShellu | ustaw `$env:PYTHONUTF8='1';$env:PYTHONIOENCODING='utf-8'` przed uruchomieniem `uv run rag ...`. |
| `make: command not found` (Windows) | używaj bezpośrednio `uv run rag <komenda>` (patrz `Makefile`). |


