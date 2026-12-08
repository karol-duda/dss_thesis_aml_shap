# Projekt: przedziały rang SHAP między seedami (szkic, 2026-12-08)

Status: **propozycja do decyzji człowieka.** Silnik nie został zmieniony. Kod
metody jeszcze nie powstał.

## 1. Motywacja

Krzywa stabilności w zależności od m (#19–#26) pokazała, że uśrednianie zbiega
do rankingu populacyjnego, ale nie usuwa remisów. Na IEEE-CIS cechy card1 i D2
mają średnią ważność 0.0770 i 0.0769 na pozycjach 10–11. Przy m=30 każda z
nich trafia do top-10 w mniej więcej połowie replikacji, a Jaccard@10 spada z
0.933 (m=10) do 0.906 (m=30). Taki top-k nie jest stabilny i nie powinien być
stabilny. Uczciwy wynik to: „ta pozycja jest niepewna”.

Pytania badawcze z przeglądu literatury:
- **PB1:** top-k z gwarancją błędu, z dopuszczeniem remisów.
- **PB4:** ile seedów trzeba, żeby przedziały rang miały nominalne pokrycie.

## 2. Literatura: co już jest (sprawdzone 2026-12-08)

- **Neuhof & Benjamini (AISTATS 2024), „Confident Feature Ranking”**
  ([PMLR](https://proceedings.mlr.press/v238/neuhof24a/neuhof24a.pdf),
  [arXiv 2307.15361](https://arxiv.org/pdf/2307.15361)). Daje symultaniczne
  przedziały rang ważności cech i zbiór top-k z górnych granic rang. Modeluje
  jednak losowość próby obserwacji, z której liczy się ważność, a nie
  retrening z innym seedem. **Tej pozycji nie ma w przeglądzie literatury. Jest
  najbliższa i zawęża nowość.**
- **Mogstad, Romano, Shaikh i Wilhelm (REStud 2024), „Inference for Ranks”**
  ([NBER w26883](https://nber.org/papers/w26883)). Ogólna teoria marginalnych
  i symultanicznych zbiorów ufności dla rang oraz zbiorów „τ-best”, czyli
  najlepszych τ populacji. Zastosowania ekonometryczne, bez związku z ML.
- **phi-Table** (arXiv 2512.07578): przedziały dla globalnego top-k SHAP
  warunkowe względem wybranego zbioru. **Laberge i in. (JMLR 2023)**: częściowy
  porządek w zbiorze Rashomona, bez GBDT. **Stability selection**: kontrola
  błędu przez częstość wyboru.

**Uczciwa ocena nowości:** sama konstrukcja przedziałów rang nie jest nowa.
Nowe byłoby:
1. źródło zmienności: retrening z innym seedem w GBDT, a nie próba obserwacji;
2. **empiryczne pokrycie sprawdzone na rozłącznych, odłożonych seedach**;
3. dane fraudowe i AML z silną nierównowagą klas.

Odpowiedź na PB4, czyli ile seedów trzeba do nominalnego pokrycia, może być
osobnym, praktycznym wynikiem. Przed ogłoszeniem nowości trzeba przeczytać
całego Neuhofa i Benjaminiego oraz poszukać „conformal Shapley” (reguła 5).

## 3. Metoda (`shapstab/methods/rank_intervals.py`)

W jednej replikacji jest m modeli z rozłącznymi seedami. Dla modelu s
liczymy jego globalną ważność G[s, j] = średnia |φ_ij| po wierszach i.

- **Cel wnioskowania:** θ_j = E_seed[G(seed, j)], czyli średnia ważność cechy
  przy losowym seedzie. Jej ranking to „ranking nieskończonego ensemble'u
  per-model”. Uwaga: to nie jest dokładnie ranking ważności SHAP samego
  ensemble'u (mean |mean φ|). Wybieram θ, bo obserwacje G[s, ·] są wtedy
  niezależne między seedami i wnioskowanie jest czyste.
- **Porównania parami:** dla par (j, l) różnice d_s = G[s, j] − G[s, l] z
  tych samych m modeli. Cechy zastępcze są ujemnie skorelowane, a parowanie
  to wykorzystuje.
- **Przedział rangi cechy j:** [1 + #{l istotnie > j}, p − #{l istotnie < j}],
  symultanicznie na poziomie 1 − α = 0.9.
- **Kontrola wielokrotności (ustalona z góry):**
  - główna: **max-t bootstrap po modelach** (B = 2000);
  - pomocnicza: Holm-t (bardziej konserwatywna).
- **Zbiory dla k = 5, 10, 20:**
  - pewne w top-k: górna granica rangi ≤ k;
  - możliwe w top-k: dolna granica ≤ k;
  - reszta jest pewnie poza top-k.
- **Wyjście dla silnika:** atrybucje lokalne ensemble'u, tak jak w
  seed_ensemble, więc testy dokładności lokalnej, PR-AUC i wierności działają
  bez zmian. Przedziały idą w `ReplicateOutput.info`.

## 4. Ewaluacja: wymaga rozszerzenia silnika (decyzja człowieka)

Obecny silnik mierzy tylko zgodność jednego wektora ważności między
replikacjami. Nie zapisuje też `info` i ważności poszczególnych modeli. Pokrycia
**nie da się więc ocenić bez zmiany `shapstab/engine/`**. Zgodnie z regułą 2
zatrzymuję się tutaj i proponuję wersję v0.6.0:

1. Silnik zapisuje dla każdej replikacji macierz G (m × p) ważności
   poszczególnych modeli oraz `info` metody.
2. **Wzorzec:** silnik sam trenuje 100 modeli referencyjnych na
   zarezerwowanych seedach (seed_base + 200 000 + i), których nie używa żadna
   replikacja, i z nich liczy rangi θ. Metoda nie ma więc wpływu na wzorzec.
   Jest to zmiana względem pierwszej wersji szkicu, która brała modele z innych
   replikacji: wtedy wzorzec pochodziłby z modeli zbudowanych przez metodę.
   Koszt: ~20 min na IEEE-CIS i ~30 min na AMLworld na przebieg.
3. **Nowe metryki** (średnie po 30 replikacjach z bootstrapem):
   - pokrycie symultaniczne: czy wszystkie rangi wzorca leżą w przedziałach;
     nominalnie ≥ 0.9;
   - pokrycie marginalne;
   - fałszywe włączenie: czy któraś cecha „pewna w top-k” jest poza top-k
     wzorca (≤ α);
   - informatywność: średnia szerokość przedziału, liczności zbiorów „pewne” i
     „możliwe” dla k = 5/10/20, Jaccard zbioru „pewne” między replikacjami.
4. **Warunek dopuszczenia (zabezpieczenie przed trywialnością):** pokrycie
   symultaniczne ≥ 0.9 minus tolerancja na szum 30 replikacji (proponuję
   0.83). Szerokość musi być raportowana obok. Przedział [1, p] zawsze ma
   pokrycie, ale nic nie mówi.
5. **Punkty odniesienia:**
   - naiwny przedział percentylowy rangi pojedynczego modelu;
   - przedziały bez korekty wielokrotności (oczekiwane zaniżone pokrycie).
6. **Ograniczenie:** wzorzec z 29·m modeli też ma szum. Przy prawdziwym remisie
   (card1/D2) jego ranga jest losowa. Dlatego dodatkowo raportuję pokrycie
   względem przedziału wzorca, czyli przecięcie przedziałów.

### Poprawka po teście dymnym (przed jakimkolwiek przebiegiem w ledgerze)

Pierwsza wersja max-t liczyła błąd standardowy od nowa w każdej próbie
bootstrapowej. Przy małym m próby z kilkoma różnymi modelami mają prawie zerowy
błąd standardowy, więc wartość krytyczna wyszła 859, a przedziały były
trywialne, [1, p]. Poprawiona wersja używa błędu standardowego z pełnej próby,
tak jak w konstrukcji Mogstada i in.

Symulacja gaussowska (p=30, jeden prawie-remis, 200 powtórzeń, nominalnie 0.90):

| m | max-t pokrycie | max-t szerokość | Holm pokrycie | Holm szerokość |
|---|---|---|---|---|
| 5 | 0.655 | 6.8 | 1.000 | 25.7 |
| 10 | 0.975 | 6.6 | 1.000 | 10.3 |
| 30 | 1.000 | 4.7 | 0.995 | 4.8 |

Wniosek: max-t przy m=5 zaniża pokrycie (bootstrap z 5 obserwacji). Od m=10
pokrycie jest co najmniej nominalne, a przedziały są wyraźnie węższe niż w
metodzie Holma. To wstępna odpowiedź na PB4, którą muszą potwierdzić prawdziwe
dane.

## 5. Koszt (MacBook Air M2, na zasilaczu)

- m=10 na IEEE-CIS i AMLworld: ~1,5 h każdy, razem **~3 h**. To czas z #21
  i #24, a nowa metoda nie trenuje dodatkowych modeli.
- m=30 (PB4: pokrycie a m): ~5 h każdy, razem **~10 h**.
- Po m = 3, 5, 20 można później sięgnąć, jeśli wyniki będą obiecujące.

## 6. Decyzje do podjęcia

1. Czy rozszerzyć silnik do v0.6.0 (pkt 4) i zamrozić? Zmiany w `engine/`
   pokażę jako diff przed zamrożeniem.
2. Czy cel θ (średnia ważność modelu przy losowym seedzie) jest właściwy?
   Alternatywa to ranking ważności SHAP samego ensemble'u, z jackknife po
   modelach.
3. Czy zaczynamy od m=10 (~3 h), a m=30 robimy dopiero, gdy pokrycie przy m=10
   będzie sensowne?
