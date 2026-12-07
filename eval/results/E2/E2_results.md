# E2 — podsumowanie eksperymentów retrievalu

## Cel i zakres

E2 porównuje pojedyncze techniki retrievalu oraz ich wybrane połączenia. Wszystkie porównywane
przebiegi używają kolekcji `rpg_structure`, tego samego golden setu i `top_k=5`. Podane wyniki są
liczone na poziomie `source` — sprawdzają zgodność z oczekiwanym `source_id`, a nie tylko sekcją.

Każdy przebieg uruchomiono z `--generate`, ale w plikach nie ma zapisanych ręcznych etykiet
(`human_label`). Raport dotyczy więc metryk retrievalu, a nie jakości odpowiedzi ocenionej przez
człowieka.

## Konfiguracja

| Parametr | Wartość |
|---|---|
| Golden set | [`golden_rpg.jsonl`](../../golden_rpg.jsonl) |
| Liczba pytań | 120 (104 z oczekiwanym źródłem, 16 bez źródła w korpusie) |
| Kolekcja | `rpg_structure` |
| Poziom oceny | `source` |
| `TOP_K` | 5 |
| Model embeddingów | `qwen3-embedding:0.6b` |
| Model rewrite | `qwen3.5:4b` |
| Kandydaci rerankera | 20 |
| Reranker | `BAAI/bge-reranker-v2-m3-int8` (FastEmbed/ONNX, CPU; bez obsługi CUDA) |

Szczegóły konfiguracji i wyniki per pytanie są zachowane w plikach JSON/Markdown w tym katalogu.
Porównanie wariantów i wyników per tag: [`E2_comparison.md`](./E2_comparison.md).

Najważniejsze przebiegi źródłowe:

- pojedyncze techniki: [Basic/dense](./20261207-195703_golden_rpg_rpg_structure_dense_qwen3.5-4b.md),
  [hybrid](./20261207-195928_golden_rpg_rpg_structure_hybrid_qwen3.5-4b.md),
  [rerank](./20261207-201358_golden_rpg_rpg_structure_rerank_qwen3.5-4b.md),
  [filtr systemu](./20261207-201618_golden_rpg_rpg_structure_system_filter_qwen3.5-4b.md)
  i [filtr systemu + rerank](./20261207-205641_golden_rpg_rpg_structure_system_filter+rerank_qwen3.5-4b.md),
  [rewrite](./20261207-201929_golden_rpg_rpg_structure_rewrite_qwen3.5-4b.md);
- [hybrid + rewrite, tryb 1](./20261207-203923_golden_rpg_rpg_structure_rewrite+hybrid_hybrid-rewrite-mode-1_qwen3.5-4b.md)
  i [tryb 2](./20261207-204225_golden_rpg_rpg_structure_rewrite+hybrid_hybrid-rewrite-mode-2_qwen3.5-4b.md);
- rewrite + hybrid + filtr:
  [tryb 1](./20261207-220443_golden_rpg_rpg_structure_rewrite+hybrid+system_filter_hybrid-rewrite-mode-1_qwen3.5-4b.md),
  [tryb 2](./20261207-220746_golden_rpg_rpg_structure_rewrite+hybrid+system_filter_hybrid-rewrite-mode-2_qwen3.5-4b.md),
  oraz z rerankiem: [tryb 1](./20261207-224043_golden_rpg_rpg_structure_rewrite+hybrid+system_filter+rerank_hybrid-rewrite-mode-1_qwen3.5-4b.md),
  [tryb 2](./20261207-225616_golden_rpg_rpg_structure_rewrite+hybrid+system_filter+rerank_hybrid-rewrite-mode-2_qwen3.5-4b.md).

## Wyniki pojedynczych technik

| Wariant | R@1 | R@3 | R@5 | MRR | foreign@5 | retrieval [s/pyt.] |
|---|---:|---:|---:|---:|---:|---:|
| Basic (dense) | 0.466 | 0.683 | 0.726 | 0.589 | 0.252 | 0.065 |
| Hybrid | 0.471 | 0.601 | 0.726 | 0.575 | 0.248 | 0.086 |
| Rerank | 0.553 | 0.736 | 0.764 | 0.671 | 0.165 | 3.045 |
| Filtr systemu | 0.562 | 0.716 | 0.755 | 0.663 | 0.079 | 0.069 |
| Rewrite | 0.538 | 0.697 | 0.745 | 0.640 | 0.227 | 0.360 |

`R@k` to recall oczekiwanego źródła w pierwszych `k` wynikach; `MRR` premiuje wysoką pozycję
pierwszego trafnego wyniku; `foreign@5` to odsetek chunków spoza oczekiwanych źródeł w top-5.

## Tryby hybrid + rewrite

Rewrite przekształca polskie pytanie w zapytanie po angielsku, używając terminów spotykanych
w podręcznikach. Dzięki temu retrieval może dopasować polskie sformułowanie do angielskiego tekstu.
Wyniki są wyszukiwane zarówno dla oryginalnego pytania, jak i dla wersji przepisanej.

- **Tryb 1**: oryginalne i przepisane zapytanie są wyszukiwane metodą hybrid, a ich wyniki łączy RRF.
- **Tryb 2**: oryginalne zapytanie używa dense search, a przepisane — hybrid search; wyniki również łączy RRF.

## Wybrane połączenia technik

| Wariant | R@1 | R@3 | R@5 | MRR | foreign@5 | retrieval [s/pyt.] |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid + rewrite, tryb 1 | 0.548 | 0.702 | 0.736 | 0.658 | 0.200 | 0.390 |
| Hybrid + rewrite, tryb 2 | 0.543 | 0.712 | 0.764 | 0.650 | 0.217 | 0.377 |
| Filtr systemu + rerank | 0.529 | 0.731 | 0.784 | 0.662 | 0.100 | 2.980 |
| Rewrite + filtr systemu | 0.601 | 0.726 | 0.774 | 0.692 | 0.060 | 0.359 |
| Rewrite + hybrid + filtr, tryb 1 | 0.596 | 0.760 | 0.784 | **0.707** | 0.067 | 0.396 |
| Rewrite + hybrid + filtr, tryb 2 | 0.596 | 0.760 | 0.788 | 0.697 | **0.060** | 0.376 |
| Powyższy tryb 1 + rerank | 0.466 | 0.731 | 0.822 | 0.635 | 0.106 | 3.397 |
| Powyższy tryb 2 + rerank | 0.524 | 0.740 | **0.832** | 0.670 | 0.088 | 3.416 |

## Wnioski

1. **Wysokie R@5 nie oznacza równie wysokiego R@1.** Dla bazy dense źródło jest w top-5 w
   72.6% przypadków, ale na pierwszym miejscu w 46.6% — różnica wynosi 26 punktów procentowych.
   System często znajduje właściwy materiał, lecz nie zawsze umieszcza go na początku listy.

2. **Sam rerank poprawia pojedynczy wariant, ale jest kosztowny.** Spośród pojedynczych technik
   daje największy wzrost R@3/R@5 względem dense: R@3 rośnie z 0.683 do 0.736, a R@5 z 0.726 do
   0.764. MRR rośnie z 0.589 do 0.671, ale średni czas retrievalu zwiększa się z 0.065 s do
   3.045 s na pytanie. W badanych przebiegach nie było obsługi CUDA, więc reranker wykonywał
   obliczenia na CPU.

3. **Filtr systemu daje duży zysk przy małym koszcie.** W pojedynczym wariancie zwiększa R@1
   o 9.6 p.p. i obniża `foreign@5` z 0.252 do 0.079, przy czasie zbliżonym do bazy. Porównanie
   per pytanie wykazało 18 poprawionych wyników MRR, 0 pogorszonych i 86 bez zmiany.

   Dodanie rerankingu do samego filtra podnosi R@5 z 0.755 do 0.784, ale obniża R@1 z 0.562
   do 0.529; MRR praktycznie się nie zmienia (0.663 → 0.662). Czas rośnie z 0.069 s do 2.980 s,
   więc w tych pomiarach połączenie nie uzasadnia kosztu, jeśli głównym celem jest MRR.

4. **Różnica między trybem 1 i 2 zależy od połączenia z filtrem.** Samo hybrid + rewrite w trybie 2
   podnosi R@5 z 0.736 do 0.764 względem trybu 1, ale ma niższe R@1 i MRR. Po dodaniu filtra oba
   tryby mają R@1=0.596; tryb 1 ma najwyższe MRR bez rerankingu (0.707), a tryb 2 nieznacznie
   wyższe R@5 (0.788) i niższe `foreign@5` (0.060).

5. **Połączenie rerankingu z rewrite, hybrid i filtrem zwiększa R@5, ale obniża pozycję
   najlepszych trafień.** Dla trybu 2 `R@5` rośnie z 0.788 do 0.832, natomiast R@1 spada z 0.596
   do 0.524, a MRR z 0.697 do 0.670. Czas retrievalu wzrasta z 0.376 s do 3.416 s na pytanie.
   W parach per pytanie po rerankingu R@1 pogorszyło się 14 razy i poprawiło 7 razy; R@5
   poprawiło się 7 razy i pogorszyło 3 razy. To potwierdza obserwację, że reranking w tej
   kombinacji częściej pomaga znaleźć trafienie w top-5 niż umieścić je na pierwszej pozycji.

6. **Praktyczny wybór zależy od celu.** Jeśli priorytetem jest stabilna pozycja trafienia przy
   krótkim czasie, warto zacząć od rewrite + filtr albo rewrite + hybrid + filtr bez rerankingu.
   Reranking warto włączać, gdy ważniejsze jest zwiększenie recall@5 i akceptowalny jest wyższy
   koszt czasu. Wszystkie podane czasy rerankingu dotyczą CPU; nie uwzględniają przyspieszenia GPU.
