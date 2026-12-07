"""Query rewriting: LLM przepisuje pytanie na zapytanie po angielsku."""

from __future__ import annotations

import re

from rag.config import Settings
from rag.llm import chat_kwargs, llm_client

REWRITE_PROMPT = """You translate questions about tabletop role-playing game
rules into English queries for searching English-language rulebooks.
Translate the user's question faithfully into natural English.

Rules:
- Preserve the original meaning and intent.
- Use standard RPG terminology when it is a clear and direct equivalent of the original expression.
- Do not infer game mechanics or add concepts that are not explicitly present in the question.
- Preserve proper names, numbers, dice notation (e.g. 8d6), and game system names.
- Do not answer the question.
- Do not summarize or turn the question into a list of keywords.
- Return only one English query on a single line.

Examples:
Question: Czy mogę podpalić przeciwnika za pomocą kuli ognia?
Query: Can I burn an enemy with the Fireball spell?

Question: Jak działa przewaga i kiedy ją mam?
Query: How does advantage work and when do I have it?

Question: Ile razy w turze mogę zaatakować na 5. poziomie?
Query: How many times can I attack per turn at level 5?

Question: Czy mogę wykonać atak okazyjny, gdy przeciwnik ucieka?
Query: Can I make an opportunity attack when an enemy moves away?"""

_cache: dict[tuple[str, str], str] = {}


def clean_rewrite(text: str) -> str:
    """Pierwsza niepusta linia odpowiedzi, bez prefiksu „Zapytanie:” i cudzysłowów."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    first = lines[0] if lines else ""
    first = re.sub(r"^(zapytanie|query)\s*:\s*", "", first, flags=re.IGNORECASE)
    return first.strip(" \"'„”«»`")


def rewrite_query(query: str, settings: Settings) -> str:
    """Zapytanie w języku podręcznika (LLM z `.env`, temperature z `LLM_TEMPERATURE`).

    Pusta odpowiedź modelu = pytanie oryginalne (lepiej nic nie zmienić niż szukać pustym).
    """
    key = (settings.llm_model, query)
    if key not in _cache:
        response = llm_client(settings).chat.completions.create(
            **chat_kwargs(settings),
            messages=[
                {"role": "system", "content": REWRITE_PROMPT},
                {"role": "user", "content": f"Question: {query}\Query:"},
            ],
        )
        _cache[key] = clean_rewrite(response.choices[0].message.content or "") or query
    return _cache[key]
