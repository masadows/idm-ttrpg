#!/usr/bin/env python3
"""Porównuje przebiegi `rag eval` zapisane w `eval/results/*.json`.

Skrypt czyta istniejące wyniki (bez ponownego liczenia metryk) i wypisuje:
- tabelę ogólną: wariant × metryki (recall@k, MRR, foreign@k, ctx, czas),
- tabelę per kategoria (tag): wariant × recall@5 / MRR,
- liczbę pytań poprawionych/pogorszonych względem pierwszego wariantu (MRR).

Użycie:
    uv run python scripts/compare_results.py \
      --run "baza=eval/results/*_rpg_structure_dense.json" \
      --run "filtr=eval/results/*_rpg_structure_system_filter.json"

Argument `--run` można powtarzać. Ścieżka może być globem – bierzemy najnowszy plik.
Wynik trafia też do `eval/results/comparison.md` (ścieżkę zmienia `--out`).
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any

METRICS = ("recall@1", "recall@3", "recall@5", "mrr", "foreign@5", "ctx_chars", "retrieval_s")
DISPLAY = {
    "recall@1": "R@1",
    "recall@3": "R@3",
    "recall@5": "R@5",
    "mrr": "MRR",
    "foreign@5": "F@5",
    "ctx_chars": "ctx",
    "retrieval_s": "ret[s]",
}
# Kolejność kategorii w tabeli; brakujące tagi są pomijane.
CATEGORY_ORDER = (
    "exact",
    "neighbors",
    "paraphrase",
    "cross_system",
    "easy",
    "medium",
    "complex",
    "multi",
    "dnd",
    "mythras",
    "sw5e",
    "unanswerable",
)


def latest(pattern: str) -> Path:
    """Najnowszy plik pasujący do wzorca (glob); bez gwiazdek – ścieżka bez zmian."""
    matches = [Path(p) for p in glob.glob(pattern)]
    if not matches:
        raise SystemExit(f"Brak plików dla wzorca: {pattern}")
    return max(matches, key=lambda p: p.stat().st_mtime)


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value: Any) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:.0f}" if value >= 100 else f"{value:.2f}"
    return str(value)


def metric_table(runs: list[tuple[str, dict[str, Any]]], title: str) -> list[str]:
    lines = [f"## {title}", "", "| wariant | " + " | ".join(DISPLAY[m] for m in METRICS) + " |"]
    lines.append("|" + "---|" * (len(METRICS) + 1))
    for name, data in runs:
        values = " | ".join(fmt(data["summary"].get(m)) for m in METRICS)
        lines.append(f"| {name} | {values} |")
    return lines


def category_table(runs: list[tuple[str, dict[str, Any]]]) -> list[str]:
    present = [tag for tag in CATEGORY_ORDER if any(tag in d["summary_by_tag"] for _, d in runs)]
    if not present:
        return []
    header = " | ".join(f"{tag} R@5 / MRR" for tag in present)
    lines = ["", "## Per kategoria (tag)", "", f"| wariant | {header} |"]
    lines.append("|" + "---|" * (len(present) + 1))
    for name, data in runs:
        cells = []
        for tag in present:
            tag_summary = data["summary_by_tag"].get(tag)
            cells.append(
                "–"
                if not tag_summary
                else f"{fmt(tag_summary.get('recall@5'))} / {fmt(tag_summary.get('mrr'))}"
            )
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def transition_counts(
    baseline: dict[str, Any], runs: list[tuple[str, dict[str, Any]]]
) -> list[str]:
    """Ile pytań poprawiło/pogorszyło MRR względem pierwszego wariantu."""
    base_rows = {row["id"]: row for row in baseline["rows"]}
    lines = ["", "## Zmiany względem pierwszego wariantu (MRR per pytanie)", ""]
    lines.append("| wariant | poprawione | pogorszone | bez zmian |")
    lines.append("|---|---:|---:|---:|")
    for name, data in runs[1:]:
        improved = worsened = same = 0
        for row in data["rows"]:
            old = base_rows.get(row["id"], {})
            if row.get("mrr") is None or old.get("mrr") is None:
                continue
            if row["mrr"] > old["mrr"]:
                improved += 1
            elif row["mrr"] < old["mrr"]:
                worsened += 1
            else:
                same += 1
        lines.append(f"| {name} | {improved} | {worsened} | {same} |")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", action="append", required=True, metavar="NAZWA=PLIK", help="wariant porównania"
    )
    parser.add_argument("--out", default="eval/results/comparison.md")
    args = parser.parse_args()

    runs: list[tuple[str, dict[str, Any]]] = []
    for spec in args.run:
        name, sep, pattern = spec.partition("=")
        if not sep:
            raise SystemExit(f"--run musi mieć postać NAZWA=PLIK: {spec!r}")
        runs.append((name, load(latest(pattern))))

    lines = ["# Porównanie przebiegów eval", ""]
    lines += metric_table(runs, "Ogółem")
    lines += category_table(runs)
    lines += transition_counts(runs[0][1], runs)
    text = "\n".join(lines) + "\n"

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"Zapisano: {out}")


if __name__ == "__main__":
    main()
