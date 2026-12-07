#!/usr/bin/env python3
"""Generuje `docs/eval_dashboard.html` – podgląd wyników `rag eval` per pytanie.

Czyta istniejące pliki `eval/results/*.json` (bez ponownych pomiarów) i złoty zbiór,
a następnie zapisuje jeden statyczny plik HTML z danymi w środku (działa offline).

Użycie:
    uv run python scripts/build_dashboard.py
    uv run python scripts/build_dashboard.py \
        --run "baza=*_section_dense.json" \
        --run "filtr=*_section_system_filter.json"

Argument `--run` można powtarzać; wartość to glob (bierzemy najnowszy plik) albo prefiks
nazwy pliku w `eval/results/`. Bez `--run` skrypt wybiera najnowsze przebiegi dla typowych
wariantów, preferując poziom `section`.

Dashboard nie uruchamia retrievalu ani LLM – pokazuje to, co już jest w `eval/results/`.
Top-k jest dostępne, bo `rag eval` zapisuje `retrieved_sources` w każdym wierszu.
"""

from __future__ import annotations

import argparse
import glob
import json
from datetime import datetime
from pathlib import Path

DEFAULT_RUNS: list[tuple[str, list[str]]] = [
    ("baza", ["*_section_dense.json", "*_dense.json", "*_dense_*.json"]),
    ("hybrid", ["*_section_hybrid.json", "*_hybrid.json", "*_hybrid_*.json"]),
    ("rerank", ["*_section_rerank.json", "*_rerank.json", "*_rerank_*.json"]),
    (
        "filtr systemu",
        [
            "*_section_system_filter.json",
            "*_system_filter.json",
            "*_system_filter_*.json",
        ],
    ),
    ("rewrite", ["*_section_rewrite.json", "*_rewrite.json", "*_rewrite_*.json"]),
    (
        "hybrid+rerank",
        [
            "*_section_hybrid+rerank.json",
            "*_hybrid+rerank.json",
            "*_hybrid+rerank_*.json",
        ],
    ),
    (
        "filtr+hybrid",
        [
            "*_section_hybrid+system_filter.json",
            "*_hybrid+system_filter.json",
            "*_hybrid+system_filter_*.json",
        ],
    ),
    (
        "rewrite+hybrid (m1)",
        ["*_rewrite+hybrid_hybrid-rewrite-mode-1*.json"],
    ),
    (
        "rewrite+hybrid (m2)",
        ["*_rewrite+hybrid_hybrid-rewrite-mode-2*.json"],
    ),
    (
        "filtr+rerank",
        [
            "*_section_system_filter+rerank.json",
            "*_system_filter+rerank.json",
            "*_system_filter+rerank_*.json",
        ],
    ),
    (
        "rewrite+rerank",
        [
            "*_section_rewrite+rerank.json",
            "*_rewrite+rerank.json",
            "*_rewrite+rerank_*.json",
        ],
    ),
    (
        "rewrite+filtr",
        [
            "*_section_rewrite+system_filter.json",
            "*_rewrite+system_filter.json",
            "*_rewrite+system_filter_*.json",
        ],
    ),
    (
        "filtr+hybrid+rerank",
        [
            "*_section_hybrid+system_filter+rerank.json",
            "*_hybrid+system_filter+rerank.json",
            "*_hybrid+system_filter+rerank_*.json",
        ],
    ),
    (
        "rewrite+hybrid+rerank (m1)",
        ["*_rewrite+hybrid+rerank_hybrid-rewrite-mode-1*.json"],
    ),
    (
        "rewrite+hybrid+rerank (m2)",
        ["*_rewrite+hybrid+rerank_hybrid-rewrite-mode-2*.json"],
    ),
    (
        "rewrite+filtr+hybrid (m1)",
        ["*_rewrite+hybrid+system_filter_hybrid-rewrite-mode-1*.json"],
    ),
    (
        "rewrite+filtr+hybrid (m2)",
        ["*_rewrite+hybrid+system_filter_hybrid-rewrite-mode-2*.json"],
    ),
    (
        "rewrite+filtr+rerank",
        [
            "*_section_rewrite+system_filter+rerank.json",
            "*_rewrite+system_filter+rerank.json",
            "*_rewrite+system_filter+rerank_*.json",
        ],
    ),
    (
        "wszystko (m1)",
        ["*_rewrite+hybrid+system_filter+rerank_hybrid-rewrite-mode-1*.json"],
    ),
    (
        "wszystko (m2)",
        ["*_rewrite+hybrid+system_filter+rerank_hybrid-rewrite-mode-2*.json"],
    ),
]
DEFAULT_GEN: list[tuple[str, list[str]]] = [
    ("baza", ["*_section_dense_*.json", "*_dense_*.json"]),
    ("najlepszy", ["*_section_*+*.json", "*_*+*.json"]),
]
FLAGS = {
    "hybrid": "--hybrid",
    "rerank": "--rerank",
    "rewrite": "--rewrite",
    "system_filter": "--system-filter",
}
ROUND_KEYS = {
    "recall@1",
    "recall@3",
    "recall@5",
    "mrr",
    "foreign@5",
    "citation_hit",
    "refusal_ok",
    "inline_cited",
}
# Kategorie w tabeli podsumowania wynikają z tagów RPG w golden, nie ze sztywnych
# kategorii z kursowego startera. Najpierw pytania specjalne (odmowa, wiele systemów),
# potem trudność; pytanie trafia do pierwszej pasującej kategorii.
CAT_ORDER = ("unanswerable", "multi")
DIFFICULTY_ORDER = ("easy", "medium", "complex")


def latest(patterns: list[str], results_dir: Path) -> Path:
    """Najnowszy plik pasujący do któregokolwiek wzorca (pierwszy wzorzec ma priorytet)."""
    for pattern in patterns:
        matches = [Path(p) for p in glob.glob(str(results_dir / pattern))]
        if matches:
            return max(matches, key=lambda p: p.stat().st_mtime)
    raise SystemExit(f"Brak plików dla wzorców: {patterns} w {results_dir}")


def resolve_run(spec: str, results_dir: Path) -> Path:
    """`label=glob` albo `label=prefiks` → ścieżka do jednego pliku JSON."""
    _, sep, pattern = spec.partition("=")
    if not sep:
        raise SystemExit(f"--run musi mieć postać ETYKIETA=GLOB: {spec!r}")
    if "*" not in pattern and not pattern.endswith(".json"):
        pattern = pattern + "*.json"
    return latest([pattern], results_dir)


def rnd(value):
    """Zaokrągla metryki do dwóch miejsc – te same liczby co w tabelach Markdown."""
    if isinstance(value, dict):
        return {
            k: (round(v, 2) if k in ROUND_KEYS and isinstance(v, float) else rnd(v))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [rnd(item) for item in value]
    return value


def load_run(path: Path) -> dict:
    data = rnd(json.loads(path.read_text(encoding="utf-8")))
    techniques = data.get("techniques", [])
    flags = " ".join(
        FLAGS[t] for t in ("hybrid", "rerank", "rewrite", "system_filter") if t in techniques
    )
    return {
        "file": path.name,
        "label": path.stem,
        "techniques": techniques,
        "flags": flags,
        "level": data.get("level", "source"),
        "filters": data.get("filters", []),
        "collection": data.get("collection"),
        "generate": bool(data.get("generate")),
        "llm": (data.get("config") or {}).get("llm_model"),
        "summary": data.get("summary", {}),
        "by_tag": data.get("summary_by_tag", {}),
        "rows": {row["id"]: row for row in data.get("rows", [])},
    }


def category(tags: list[str]) -> str:
    for tag in CAT_ORDER:
        if tag in tags:
            return tag
    for tag in DIFFICULTY_ORDER:
        if tag in tags:
            return tag
    return "inne"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="eval/results")
    parser.add_argument("--golden", default="eval/golden_rpg.jsonl")
    parser.add_argument("--out", default="docs/eval_dashboard.html")
    parser.add_argument(
        "--run", action="append", help="ETYKIETA=GLOB (można powtarzać); domyślnie typowe warianty"
    )
    parser.add_argument(
        "--gen", action="append", help="ETYKIETA=GLOB dla przebiegów z --generate (można powtarzać)"
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    golden = Path(args.golden)
    if args.run:
        runs = [(spec.partition("=")[0], resolve_run(spec, results_dir)) for spec in args.run]
    else:
        runs = []
        for label, patterns in DEFAULT_RUNS:
            try:
                runs.append((label, latest(patterns, results_dir)))
            except SystemExit:
                continue
    if not runs:
        raise SystemExit(f"Brak plików wyników w {results_dir}. Uruchom najpierw: uv run rag eval")
    if args.gen:
        gens = [
            (label, resolve_run(f"{label}={spec}", results_dir))
            for label, spec in [tuple(part.split("=", 1)) for part in args.gen]
        ]
    else:
        gens = []
        for label, patterns in DEFAULT_GEN:
            try:
                path = latest(patterns, results_dir)
            except SystemExit:
                continue
            if json.loads(path.read_text(encoding="utf-8")).get("generate"):
                gens.append((label, path))

    questions = []
    for line in golden.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        q = json.loads(line)
        tags = q.get("tags", [])
        questions.append(
            {
                "id": q["id"],
                "question": q["question"],
                "answer": q.get("answer", ""),
                "source_ids": q.get("source_ids", []),
                "section_ids": q.get("section_ids", []),
                "entry_ids": q.get("entry_ids", []),
                "quotes": q.get("quotes", {}),
                "review_note": q.get("review_note", ""),
                "needs_review": bool(q.get("needs_review")),
                "tags": tags,
                "cat": category(tags),
            }
        )

    data = {
        "golden": str(golden),
        "built": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "questions": questions,
        "categories": [
            c
            for c in (*CAT_ORDER, *DIFFICULTY_ORDER, "inne")
            if any(q["cat"] == c for q in questions)
        ],
        "tags": sorted({tag for q in questions for tag in q["tags"]}),
        "runs": [{**load_run(path), "label": label} for label, path in runs],
        "gens": [{**load_run(path), "label": label} for label, path in gens],
    }
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(TEMPLATE.replace("__DATA__", payload), encoding="utf-8")
    print(
        f"Zapisano {out}: {len(questions)} pytań, {len(data['runs'])} wariantów, "
        f"{len(data['gens'])} przebiegi z --generate"
    )


TEMPLATE = r"""<!doctype html>
<html lang="pl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ewaluacja RAG – wyniki per pytanie</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Serif:wght@500;600&display=swap">
<style>
:root {
  --bg: #f6f7f9; --surface: #ffffff; --fg: #1b2330; --muted: #5d6878; --line: #dde2ea;
  --accent: #23578f; --accent-soft: #e3ecf7; --good: #1d7a55; --good-soft: #dff3ea;
  --bad: #b23a2e; --bad-soft: #f8e1de; --mark: #fff1b8;
  --font-body: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
  --font-display: "IBM Plex Serif", Georgia, serif;
  --font-mono: "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, monospace;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #12161d; --surface: #1a2029; --fg: #e4e8ee; --muted: #9aa5b4; --line: #2c3440;
    --accent: #7fb0e8; --accent-soft: #1f2f44; --good: #6fd3a5; --good-soft: #17322a;
    --bad: #f08c80; --bad-soft: #3a1f1c; --mark: #5a4a12; color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --bg: #12161d; --surface: #1a2029; --fg: #e4e8ee; --muted: #9aa5b4; --line: #2c3440;
  --accent: #7fb0e8; --accent-soft: #1f2f44; --good: #6fd3a5; --good-soft: #17322a;
  --bad: #f08c80; --bad-soft: #3a1f1c; --mark: #5a4a12; color-scheme: dark;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--fg); font: 15px/1.5 var(--font-body); }
main { max-width: 1180px; margin: 0 auto; padding: 28px 16px 64px; }
h1 { font: 600 28px/1.2 var(--font-display); margin: 0 0 4px; }
h2 { font: 600 20px/1.3 var(--font-display); margin: 36px 0 10px; }
.meta { color: var(--muted); font-size: 13px; }
.note { background: var(--accent-soft); border-radius: 8px; padding: 10px 14px; font-size: 14px; margin: 14px 0; }
code, .mono { font-family: var(--font-mono); font-size: 13px; }
.scroll { overflow-x: auto; border: 1px solid var(--line); border-radius: 10px; background: var(--surface); }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { padding: 7px 10px; text-align: left; border-bottom: 1px solid var(--line); vertical-align: top; }
th { font-weight: 600; color: var(--muted); font-size: 12.5px; background: var(--bg); position: sticky; top: 0; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
tr:last-child td { border-bottom: none; }
.controls { display: flex; flex-wrap: wrap; gap: 10px 18px; align-items: center; margin: 10px 0 12px; }
.controls label { font-size: 13px; color: var(--muted); display: flex; gap: 6px; align-items: center; }
select { font: inherit; font-size: 14px; padding: 4px 8px; border: 1px solid var(--line); border-radius: 6px; background: var(--surface); color: var(--fg); }
.chips { display: flex; flex-wrap: wrap; gap: 6px; }
.chip { border: 1px solid var(--line); background: var(--surface); color: var(--fg); border-radius: 999px; padding: 3px 11px; font: inherit; font-size: 13px; cursor: pointer; }
.chip[aria-pressed="true"] { background: var(--accent); border-color: var(--accent); color: var(--surface); }
.counts { font-size: 13px; color: var(--muted); }
.counts b.g { color: var(--good); } .counts b.b { color: var(--bad); }
tr.q { cursor: pointer; }
tr.q:hover td, tr.q.open td { background: var(--accent-soft); }
.tag, .badge { display: inline-block; font-size: 11.5px; padding: 1px 7px; border-radius: 999px; background: var(--bg); border: 1px solid var(--line); color: var(--muted); white-space: nowrap; }
.badge.warn { color: var(--bad); border-color: var(--bad); }
.st { font-weight: 600; white-space: nowrap; }
.st.fixed { color: var(--good); } .st.broken { color: var(--bad); } .st.same { color: var(--muted); font-weight: 400; }
.qid { font-family: var(--font-mono); font-size: 13px; white-space: nowrap; }
tr.detail > td { background: var(--surface); padding: 14px 16px 20px; }
tr.detail tr.hl td { background: var(--mark); }
.detail h3 { font-size: 14px; margin: 16px 0 6px; color: var(--muted); font-weight: 600; }
.detail h3:first-child { margin-top: 0; }
.qtext { font-size: 17px; font-weight: 500; margin: 0 0 6px; }
.src { border-left: 3px solid var(--accent); padding: 4px 10px; margin: 6px 0; background: var(--bg); border-radius: 0 6px 6px 0; }
.src .sid { font-family: var(--font-mono); font-size: 12.5px; overflow-wrap: anywhere; }
.quote { font-size: 14px; margin-top: 2px; }
.cmd { display: flex; gap: 8px; align-items: flex-start; background: #0f1720; color: #e8eef0; border-radius: 6px; padding: 8px 10px; margin: 4px 0; }
.cmd code { color: #e8eef0; flex: 1; white-space: pre-wrap; word-break: break-word; }
.cmd button { font: inherit; font-size: 12px; border: 1px solid #4a5868; background: transparent; color: #cfd8e0; border-radius: 5px; padding: 1px 8px; cursor: pointer; }
.ans { background: var(--bg); border-radius: 8px; padding: 10px 12px; margin: 6px 0; font-size: 14px; }
.ans .hdr { font-size: 12.5px; color: var(--muted); margin-bottom: 4px; }
.ok { color: var(--good); font-weight: 600; } .ko { color: var(--bad); font-weight: 600; }
.best { font-weight: 600; color: var(--accent); }
.rw { font-size: 13px; color: var(--muted); }
.hit { color: var(--good); font-weight: 600; }
.miss { color: var(--muted); }
@media (max-width: 640px) { .hide-sm { display: none; } h1 { font-size: 23px; } }
</style>
</head>
<body>
<main>
  <h1>Ewaluacja RAG: wyniki per pytanie</h1>
  <div class="meta" id="meta"></div>
  <div class="note">Ten plik jest generowany z <code>eval/results/*.json</code> przez
  <code>scripts/build_dashboard.py</code>. Eval zapisuje top-k (<code>retrieved_sources</code>),
  więc w szczegółach pytania widać, co faktycznie trafiło do kontekstu.</div>

  <h2>Warianty × kategorie (Recall@5 / MRR)</h2>
  <div class="scroll"><table id="summary"></table></div>
  <div id="gensum"></div>

  <h2>Pytania</h2>
  <div class="controls">
    <label>porównaj <select id="selA"></select></label>
    <label>z <select id="selB"></select></label>
    <div class="chips" id="cats"></div>
    <div class="chips" id="stats"></div>
  </div>
  <div class="counts" id="counts"></div>
  <div class="scroll" style="margin-top:8px"><table id="list"></table></div>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('data').textContent);
const Q = Object.fromEntries(D.questions.map(q => [q.id, q]));
const state = { a: 0, b: 1, cat: 'wszystkie', tag: 'wszystkie', st: 'wszystkie', open: null };

const f2 = v => v == null ? '–' : v.toFixed(2).replace('.', ',');
const pct = v => v == null ? '–' : Math.round(v * 100) + '%';
const ms = s => s == null ? '–' : (s < 1 ? Math.round(s * 1000) + ' ms' : s.toFixed(2).replace('.', ',') + ' s');
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

function meta() {
  const r0 = D.runs[0];
  document.getElementById('meta').textContent =
    `${D.golden} · ${D.questions.length} pytań · kolekcja ${r0.collection} · wygenerowano ${D.built}`;
}

function summary() {
  let h = '<tr><th>Wariant</th>' + D.categories.map(c => `<th class="num">${esc(c)}</th>`).join('') +
          '<th class="num">Ogółem</th><th class="num">foreign@5</th><th class="num">Czas do kontekstu</th></tr>';
  for (const r of D.runs) {
    const meta = [r.level, r.flags || 'bez przełączników', (r.filters || []).length ? 'filtr: ' + r.filters.join(', ') : ''].filter(Boolean).join(' · ');
    h += `<tr><td><b>${esc(r.label)}</b><div class="rw mono">${esc(meta)}</div></td>`;
    for (const c of D.categories) { const t = r.by_tag[c] || {}; h += `<td class="num">${f2(t['recall@5'])} / ${f2(t.mrr)}</td>`; }
    const s = r.summary;
    h += `<td class="num"><b>${f2(s['recall@5'])} / ${f2(s.mrr)}</b></td><td class="num">${f2(s['foreign@5'])}</td><td class="num">${ms(s.retrieval_s)}</td></tr>`;
  }
  document.getElementById('summary').innerHTML = h;
  if (D.gens.length) {
    let g = '<h2>Odpowiedzi (przebiegi z --generate)</h2><div class="scroll"><table><tr><th>Wariant</th><th class="num">Model cytuje właściwy ustęp</th><th class="num">Poprawna odmowa / odpowiedź</th><th class="num">Czas odpowiedzi</th><th class="hide-sm">LLM</th></tr>';
    for (const r of D.gens) {
      const s = r.summary;
      g += `<tr><td><b>${esc(r.label)}</b><div class="rw mono">${esc(r.flags || 'bez przełączników')} --generate</div></td><td class="num">${pct(s.citation_hit)}</td><td class="num">${pct(s.refusal_ok)}</td><td class="num">${ms(s.latency_s)}</td><td class="hide-sm mono">${esc(r.llm)}</td></tr>`;
    }
    g += '</table></div><div class="rw" style="margin-top:6px">„citation_hit”: co najmniej jeden cytowany fragment pochodzi ze złotego źródła. „refusal_ok”: model odpowiedział na pytanie z dokumentów albo odmówił na pytanie spoza nich.</div>';
    document.getElementById('gensum').innerHTML = g;
  }
}

function status(id) {
  const ra = D.runs[state.a].rows[id], rb = D.runs[state.b].rows[id];
  if (!ra || !rb || ra.mrr == null || rb.mrr == null) return 'n/d';
  const d = rb.mrr - ra.mrr;
  if (d > 1e-9) return 'fixed';
  if (d < -1e-9) return 'broken';
  return 'same';
}
const ST_LABEL = { fixed: 'poprawione', broken: 'pogorszone', same: 'bez zmian', 'n/d': 'n/d' };

function controls() {
  const opts = D.runs.map((r, i) => `<option value="${i}">${esc(r.label)}</option>`).join('');
  const sa = document.getElementById('selA'), sb = document.getElementById('selB');
  sa.innerHTML = opts; sb.innerHTML = opts;
  sa.value = state.a; sb.value = state.b;
  sa.onchange = () => { state.a = +sa.value; render(); };
  sb.onchange = () => { state.b = +sb.value; render(); };
  chips('cats', ['wszystkie', ...D.tags], 'tag');
  chips('stats', ['wszystkie', 'poprawione', 'pogorszone', 'bez zmian'], 'st');
}
function chips(el, vals, key) {
  const box = document.getElementById(el);
  box.innerHTML = vals.map(v => `<button class="chip" data-v="${esc(v)}">${esc(v)}</button>`).join('');
  box.querySelectorAll('button').forEach(b => b.onclick = () => { state[key] = b.dataset.v; render(); });
}

function render() {
  for (const [el, key] of [['cats', 'tag'], ['stats', 'st']])
    document.querySelectorAll(`#${el} button`).forEach(b => b.setAttribute('aria-pressed', b.dataset.v === state[key]));
  document.getElementById('selA').value = state.a; document.getElementById('selB').value = state.b;
  const A = D.runs[state.a], B = D.runs[state.b];
  let n = { fixed: 0, broken: 0, same: 0 };
  let h = `<tr><th>Pytanie</th><th class="hide-sm">Tagi</th><th class="num">${esc(A.label)}<br>R@5 / MRR</th><th class="num">${esc(B.label)}<br>R@5 / MRR</th><th class="num hide-sm">foreign@5</th><th>Zmiana MRR</th></tr>`;
  for (const q of D.questions) {
    if (state.cat !== 'wszystkie' && q.cat !== state.cat) continue;
    if (state.tag !== 'wszystkie' && !q.tags.includes(state.tag)) continue;
    const st = status(q.id);
    if (st in n) n[st]++;
    if (state.st !== 'wszystkie' && ST_LABEL[st] !== state.st) continue;
    const ra = A.rows[q.id] || {}, rb = B.rows[q.id] || {};
    const open = state.open === q.id;
    h += `<tr class="q${open ? ' open' : ''}" data-id="${q.id}"><td><span class="qid">${q.id}</span> ${esc(q.question)}${q.needs_review ? ' <span class="badge warn">review</span>' : ''}</td>` +
         `<td class="hide-sm">${q.tags.map(t => `<span class="tag">${esc(t)}</span>`).join(' ')}</td>` +
         `<td class="num">${f2(ra['recall@5'])} / ${f2(ra.mrr)}</td><td class="num">${f2(rb['recall@5'])} / ${f2(rb.mrr)}</td>` +
         `<td class="num hide-sm">${f2(ra['foreign@5'])} → ${f2(rb['foreign@5'])}</td>` +
         `<td><span class="st ${st === 'n/d' ? 'same' : st}">${ST_LABEL[st]}</span></td></tr>`;
    if (open) h += `<tr class="detail"><td colspan="6">${detail(q)}</td></tr>`;
  }
  document.getElementById('list').innerHTML = h;
  document.getElementById('counts').innerHTML =
    `${esc(B.label)} względem ${esc(A.label)}${state.tag !== 'wszystkie' ? ' (' + esc(state.tag) + ')' : ''}: ` +
    `<b class="g">poprawione ${n.fixed}</b> · <b class="b">pogorszone ${n.broken}</b> · bez zmian ${n.same}`;
  document.querySelectorAll('#list tr.q').forEach(tr => tr.onclick = () => {
    state.open = state.open === tr.dataset.id ? null : tr.dataset.id; render();
  });
  document.querySelectorAll('#list .cmd button').forEach(b => b.onclick = e => {
    e.stopPropagation();
    const t = b.parentElement.querySelector('code').textContent;
    try { navigator.clipboard.writeText(t); b.textContent = 'skopiowano'; } catch (_) {}
  });
  writeHash();
}

function expected(q) { return new Set([...q.source_ids, ...q.section_ids]); }

function retrieved(q, run) {
  const row = run.rows[q.id] || {};
  const ids = expected(q);
  const items = (row.retrieved_sources || []).slice(0, 5);
  if (!items.length) return '<div class="rw">brak zapisanych źródeł (starszy format eval?)</div>';
  return items.map((s, i) => {
    const hit = s.source_ids.some(sid => ids.has(sid));
    return `<div class="src"><span class="sid ${hit ? 'hit' : 'miss'}">[${i + 1}] ${esc(s.source_ids.join(', '))}</span>` +
           `<span class="rw"> chunk ${esc(s.chunk_index)}</span></div>`;
  }).join('');
}

function detail(q) {
  let h = `<h3>Pytanie</h3><p class="qtext">${esc(q.question)}</p>`;
  h += `<div class="rw">Tagi: ${q.tags.map(esc).join(', ')}${q.needs_review ? ' · <span class="badge warn">do przeglądu</span>' : ''}</div>`;
  if (q.review_note) h += `<div class="rw">Nota audytu: ${esc(q.review_note)}</div>`;
  h += '<h3>Oczekiwane źródła (source_ids)</h3>';
  if (!q.source_ids.length) h += '<div>Brak – pytanie spoza dokumentów, oczekiwana odmowa.</div>';
  for (const sid of q.source_ids) {
    const quote = q.quotes && q.quotes[sid];
    h += `<div class="src"><span class="sid">${esc(sid)}</span>` +
         (quote ? `<div class="quote">„${esc(quote)}”</div>` : '<div class="rw">brak cytatu</div>') + '</div>';
  }
  if (q.section_ids.length) h += `<div class="rw">section_ids: ${q.section_ids.map(esc).join(', ')}</div>`;
  if (q.entry_ids.length) h += `<div class="rw">entry_ids (zachowane oryginały): ${q.entry_ids.map(esc).join(', ')}</div>`;
  h += `<h3>Odpowiedź wzorcowa</h3><div>${esc(q.answer)}</div>`;

  h += '<h3>Metryki we wszystkich wariantach</h3><div class="scroll"><table><tr><th>Wariant</th><th class="num">R@1</th><th class="num">R@3</th><th class="num">R@5</th><th class="num">MRR</th><th class="num">foreign@5</th><th class="num hide-sm">ctx</th><th class="num hide-sm">czas</th></tr>';
  const r5 = D.runs.map(r => (r.rows[q.id] || {})['recall@5']);
  const max5 = Math.max(...r5.filter(v => v != null));
  D.runs.forEach((r, i) => {
    const x = r.rows[q.id] || {};
    const sel = i === state.a || i === state.b;
    h += `<tr${sel ? ' class="hl"' : ''}><td>${esc(r.label)} <span class="rw">(${esc(r.level)})</span>` +
         (x.rewritten_query ? `<div class="rw">przepisane: „${esc(x.rewritten_query)}”</div>` : '') +
         (x.filter ? `<div class="rw">filtr: <span class="mono">${esc(JSON.stringify(x.filter))}</span></div>` : '') + '</td>' +
         `<td class="num">${f2(x['recall@1'])}</td><td class="num">${f2(x['recall@3'])}</td>` +
         `<td class="num${x['recall@5'] != null && x['recall@5'] === max5 ? ' best' : ''}">${f2(x['recall@5'])}</td>` +
         `<td class="num">${f2(x.mrr)}</td><td class="num">${f2(x['foreign@5'])}</td>` +
         `<td class="num hide-sm">${x.ctx_chars ?? '–'}</td><td class="num hide-sm">${ms(x.retrieval_s)}</td></tr>`;
  });
  h += '</table></div>';

  h += '<h3>Top-5 zapisane przez eval</h3>';
  for (const i of [state.a, state.b]) {
    const r = D.runs[i];
    h += `<div class="rw"><b>${esc(r.label)}</b> (${esc(r.level)})</div>${retrieved(q, r)}`;
  }

  h += '<h3>Podgląd pełnego kontekstu (uruchom w repo)</h3>';
  for (const i of [state.a, state.b]) {
    const r = D.runs[i];
    const args = ['--show-context', r.flags, ...(r.filters || []).map(f => `--filter "${f}"`)].filter(Boolean).join(' ');
    h += `<div class="rw">${esc(r.label)}</div><div class="cmd"><code>make ask Q="${esc(q.question.replace(/"/g, '\\"'))}" ARGS="${esc(args)}"</code><button>kopiuj</button></div>`;
  }

  const gens = D.gens.filter(g => g.rows[q.id]);
  if (gens.length) {
    h += '<h3>Odpowiedzi modelu (przebiegi z --generate)</h3>';
    for (const g of gens) {
      const x = g.rows[q.id];
      const yn = v => v == null ? '–' : (v ? '<span class="ok">✓</span>' : '<span class="ko">✗</span>');
      h += `<div class="ans"><div class="hdr"><b>${esc(g.label)}</b> · R@5 ${f2(x['recall@5'])} · cytaty ${esc(JSON.stringify(x.citations || []))} · ` +
           `citation_hit ${yn(x.citation_hit)} · refusal_ok ${yn(x.refusal_ok)} · ${ms(x.latency_s)}</div>${esc(x.answer)}</div>`;
    }
  }
  return h;
}

function writeHash() {
  const p = new URLSearchParams({ a: state.a, b: state.b });
  if (state.cat !== 'wszystkie') p.set('cat', state.cat);
  if (state.tag !== 'wszystkie') p.set('tag', state.tag);
  if (state.st !== 'wszystkie') p.set('st', state.st);
  if (state.open) p.set('q', state.open);
  history.replaceState(null, '', '#' + p.toString());
}
function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  const idx = v => { const i = D.runs.findIndex(r => r.label === v); return i >= 0 ? i : (isNaN(+v) ? null : +v); };
  if (p.has('a') && idx(p.get('a')) != null) state.a = idx(p.get('a'));
  if (p.has('b') && idx(p.get('b')) != null) state.b = idx(p.get('b'));
  state.cat = p.get('cat') || 'wszystkie';
  state.tag = p.get('tag') || 'wszystkie';
  state.st = p.get('st') || 'wszystkie';
  state.open = Q[p.get('q')] ? p.get('q') : null;
}

meta(); summary(); readHash(); controls(); render();
window.addEventListener('hashchange', () => { readHash(); render(); });
if (state.open) document.querySelector(`tr.q[data-id="${state.open}"]`)?.scrollIntoView({ block: 'start' });
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
