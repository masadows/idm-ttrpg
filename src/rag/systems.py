"""Reguła wyboru systemu RPG z treści pytania.
Ręczny filtr `--filter system=...` ma pierwszeństwo przed tą regułą.
"""

from __future__ import annotations

import re

# Kolejność ma znaczenie tylko dla dokumentacji; przy >1 dopasowaniu i tak nie filtrujemy.
SYSTEM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("D&D 5e", re.compile(r"(?i)\bD\s*&\s*D\b|\bDnD\b|Dungeons?\s*(?:&|and)?\s*Dragons")),
    ("Mythras", re.compile(r"(?i)\bmythras\b")),
    ("SW5e", re.compile(r"(?i)\bsw5e\b|\bstar\s*wars\b")),
)


def system_for_question(question: str) -> str | None:
    """System nazwany w pytaniu albo `None`, gdy nie ma go wcale lub jest ich kilka."""
    found = [name for name, pattern in SYSTEM_PATTERNS if pattern.search(question)]
    return found[0] if len(found) == 1 else None
