# Przykłady pokazujące działanie wyszukiwania w sieci

## Pytanie bez odpowiedzi w korpusie
Wywołanie narzędzia websearch pozwala systemowi odpowiedzieć na pytanie, które nie ma odpowiedzi w korpusie dokumentów.
### Wyłączony dostęp do internetu
```
> make agent Q="Jaka jest cena fizycznego podręcznika Mythras w PLN?" ARGS=--no-web
uv run rag agent "Jaka jest cena fizycznego podrŕcznika Mythras w PLN?" --no-web
retrieval dense (bazowy, bez dodatkowych technik) · internet: wyłączony
🔧 {'name': 'search_docs', 'query': 'cena podręcznika Mythras PLN', 'k': 5}
Źródło: Mythras 2E › Appendix: Play Aids, s. 301
Mythras 2E › Appendix: Play Aids
M
ythras has plenty of play aids and resources, many of
which are free to use or download, and we have listed
our favourites in this section. Over the next three pages
we also provide a character sheet and a combat tra…
Na podstawie dostępnych wyników wyszukiwania nie ma informacji o cenie fizycznego podręcznika Mythras w złotych (PLN).

Podręczniki Mythras są dostępne do pobrania za darmo lub jako drukowane wydania, ale ceny tych wydawnictw nie są wymienione w źródłach.
```
### Włączony dostęp do internetu
```
> make agent Q="Jaka jest cena fizycznego podręcznika Mythras w PLN?"
uv run rag agent "Jaka jest cena fizycznego podrŕcznika Mythras w PLN?"
retrieval dense (bazowy, bez dodatkowych technik) · internet: włączony
🔧 {'name': 'search_web', 'query': 'Mythras physical book price Poland PLN'}
[1] Pete Nash Mythras Core Rules - Allegro
    https://allegro.pl/produkt/mythras-core-rules-nash-pete-whitaker-lawrence-ed6af2bb-cd4d-4097-a792-af991b0c349f
    Mythras Core Rules Nash Pete ,Whitaker Lawrence za 269.99PLN, kod producenta: 9781911471066 • ☝ Darmowa dostawa z Allegro Smart! • Najwięc…
Na podstawie wyników wyszukiwania w internecie, cena fizycznego podręcznika Mythras Core Rules (autorzy: Pete Nash i Lawrence Whitaker) wynosi około 269,99 PLN. Oferta ta jest dostępna na Allegro.

Źródło: Allegro – Mythras Core Rules
```

## Proste pytanie z odpowiedzią w korpusie
Gdy relewantne informacje znajdują się w korpusie i są znajdowane przez mechanizm RAG, system może odpowiedzieć na pytanie bez konieczności korzystania z wyszukiwania w sieci.
### Wyłączony dostęp do internetu
```
> make agent Q="Czym jest i jak działa przewaga (advantage) w D&D 5e?" ARGS=--no-web
uv run rag agent "Czym jest i jak dzia│a przewaga (advantage) w D&D 5e?" --no-web
retrieval dense (bazowy, bez dodatkowych technik) · internet: wyłączony
🔧 {'name': 'search_docs', 'query': 'przewaga advantage D&D 5e jak działa', 'k': 4}
Źródło: Star Wars 5e – Player's Handbook › Introduction › How to Play, s. 9
Star Wars 5e – Player's Handbook › Introduction › How to Play
you use the 17. More detailed rules for advantage and
disadvantage are presented in chapter 7. This simple
rule governs the resolution of most tasks in D&D play.
…
W systemie D&D 5e (a nie Star Wars 5e, jak błędnie sugerują niektóre wyniki wyszukiwania) przewaga (advantage) i nieprzewaga (disadvantage) to mechanizmy wpływające na wynik rzutu kością dwunastoznaczową (d20).

Oto jak działają:

 • Przewaga (Advantage):
    • Gdy masz przewagę, rzucaj dwie kostki d20.
    • Do wyniku dodajesz tylko jedną z nich – zawsze tę, która daje wyższy wynik.
    • Przykład: Jeśli masz przewagę i rzutujeś 17 oraz 5, używasz wyniku 17.
 • Nieprzewaga (Disadvantage):
    • Gdy masz nieprzewagę, również rzucaj dwie kostki d20.
    • Do wyniku dodajesz tylko jedną z nich – zawsze tę, która daje niższy wynik.
    • Przykład: Jeśli masz nieprzewagę i rzutujeś 17 oraz 5, używasz wyniku 5.
 • Zasady kombinacji:
    • Jeśli sytuacje w grze nadają Ci jednocześnie przewagę i nieprzewagę (np. jeden efekt daje +Advantage, a drugi -Disadvantage), traktuje się to jako brak żadnej z nich – rzucaj jedną kostkę d20.
    • Jeśli masz dwie sytuacje nadające przewagę, nadal rzucaj tylko dwie kostki i bierzesz najwyższy wynik (nie trzy).
 • Rerolowanie:
    • Jeśli posiadasz przewagę lub nieprzewagę i jakiś element gry pozwala Ci na ponowne rzucenie kością (np. cecha rasowa), możesz użyć tej możliwości, aby przerolać jedną z kostek d20.

Źródło: D&D 5e – Player's Basic Rules › Introduction oraz D&D 5e – Player's Handbook › Chapter 7: Using Ability Scores › Advantage and Disadvantage.
```
### Włączony dostęp do internetu
```
> make agent Q="Czym jest i jak działa przewaga (advantage) w D&D 5e?"
uv run rag agent "Czym jest i jak dzia│a przewaga (advantage) w D&D 5e?"
retrieval dense (bazowy, bez dodatkowych technik) · internet: włączony
🔧 {'name': 'search_docs', 'query': 'przewaga advantage D&D 5e zasady działanie', 'k': 4}
Źródło: Star Wars 5e – Player's Handbook › Introduction › How to Play, s. 9
Star Wars 5e – Player's Handbook › Introduction › How to Play
you use the 17. More detailed rules for advantage and
disadvantage are presented in chapter 7. This simple
rule governs the resolution of most tasks in D&D play.
…
W D&D 5e przewaga (ang. advantage) to mechanizm, który zwiększa szanse na sukces w rzucie kością podczas wykonywania czynności wymagających rzutu (np. ataku, sprawdzania umiejętności lub odrzucenia zaklęcia).

Oto jak działa:

 • Mechanika: Gdy masz przewagę, rzuca się dwie razy kością szóstą (d20) i przyjmuje wynik wyższy z obu rzutów.
 • Przykład: Jeśli masz przewagę i rzuć 17 oraz 5, używasz wyniku 17. Gdybyś miał niekorzystną sytuację (disadvantage), użyłbyś by 5.
 • Wielokrotne źródła: Jeśli kilka sytuacji jednocześnie daje Ci przewagę, nadal wykonujesz tylko jeden dodatkowy rzut. Nie dodaje się do siebie liczby rzutów.
 • Konflikt z niekorzystną sytuacją: Jeśli jedna sytuacja nadaje Ci przewagę, a druga narzuca niekorzyść (disadvantage), efekt tych dwóch sytuacji się znosi – wykonujesz zwykły rzut jednym kością.

Warto również pamiętać, że w niektórych przypadkach (np. dzięki specjalnym zdolnościom) możesz mieć możliwość ponownego rzutu (reroll). Jeśli masz przewagę i otrzymasz taką możliwość, możesz użyć jej tylko do jednego z dwóch rzutów – wybierasz, który z nich chcesz
przerzucić.

Źródło: Star Wars 5e – Player's Handbook › Chapter 7: Using Ability Scores › Advantage and Disadvantage, s. 209
```