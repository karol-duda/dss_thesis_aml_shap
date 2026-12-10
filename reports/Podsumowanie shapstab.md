# Podsumowanie follow-upu: shapstab (stan na 2026-12-10)

Follow-up pracy magisterskiej o niestabilności rankingów SHAP między seedami
XGBoost. Zbudowano zamrożony silnik ewaluacyjny `shapstab` i przetestowano w nim
metody stabilizacji SHAP na trzech zbiorach: syntetycznym, IEEE-CIS i IBM AMLworld
HI-Small. Wszystkie liczby pochodzą z `results/ledger.jsonl` (wpisy #0–#28) i
`results/runs/`. Szczegóły protokołu i pełne tabele są w `shapstab/README.md`.

## 1. Najważniejsze wnioski

1. **Niestabilność z pracy magisterskiej się replikuje.** Pojedynczy model ma
   Jaccard@5 między seedami 0.715 na IEEE-CIS (bez wycieku danych z pracy)
   i 0.694 na AMLworld, wobec 0.692 w pracy. Ten sam poziom występuje na dwóch
   różnych zbiorach i przy mniejszym modelu.
2. **Uśrednianie seedów to najprostsza skuteczna metoda.** Ensemble 5 seedów
   poprawia stabilność na wszystkich trzech zbiorach i nie pogarsza PR-AUC.
   Ensemble 30 seedów daje Jaccard@5 1.000 na IEEE-CIS i 0.978 na AMLworld.
   Krzywa stabilności w zależności od m (sekcja 3) pokazuje szybki wzrost do
   m≈10 i nasycenie przy m=20–30. PR-AUC nie zależy od m.
3. **DASH nie daje stabilności ponad to, co daje samo uśrednianie.** Przy tej
   samej liczbie wyjaśnianych modeli (30) ensemble seedów jest co najmniej tak
   stabilny jak DASH na IEEE-CIS. Na AMLworld jest stabilniejszy na każdej
   metryce, a przedziały ufności wykluczają zero. DASH jest 2–13× droższy.
   Tylko na IEEE-CIS miał lepsze PR-AUC. Na zbiorze syntetycznym i na AMLworld
   jest niedopuszczalny z powodu spadku PR-AUC.
4. **Ważenie klas nie stabilizuje SHAP w sposób dopuszczalny.** Efekt z pracy
   (+0.173 Jaccard@5) nie replikuje się na IEEE-CIS (−0.041, CI obejmuje 0).
   Na AMLworld stabilność rośnie, ale PR-AUC spada z 0.527 do 0.321. Za każdym
   razem przebieg jest niedopuszczalny.
5. **Top-k nie zawsze da się ustabilizować.** Na IEEE-CIS Jaccard@10 spada z
   0.933 (m=10) do 0.906 (m=30). Na 10. miejscu są dwie cechy o niemal równej
   ważności (card1 0.0770, D2 0.0769), więc każda trafia do top-10 w mniej
   więcej połowie replikacji. Uśrednianie zbiega do prawdziwego rankingu, a
   remis na progu k zostaje. Wtedy trzeba raportować niepewność rang, a nie
   próbować jej usunąć. To mocny argument za kierunkiem badań z punktu 4
   w sekcji 5.
6. **Przedziały rang między seedami działają (v0.6.0, #27–#28).** Metoda
   `rank_intervals` (m=10, max-t, nominalnie 90%) pokrywa rangi wzorca ze 100
   niezależnych modeli: łącznie dla top-30 1.000 na IEEE-CIS i 0.967 na
   AMLworld. Żadna cecha nie została fałszywie uznana za „pewną w top-k”.
   Średnia szerokość przedziału to 12 pozycji na IEEE-CIS i 4,5 na AMLworld. Na
   IEEE-CIS ~8 z 10 cech top-10 jest pewnych w każdej replikacji, a remis
   card1/D2 zostaje uczciwie oznaczony jako „możliwy”. Bez korekty
   wielokrotności pokrycie spada do 0.5–0.6, a Holm daje bezużyteczne
   przedziały przy 440 cechach (porównania post-hoc w README).
7. **Nowości naukowej w samym uśrednianiu nie ma.** Przegląd literatury (DASH,
   RID, Ley i in.) już to opisuje. Wkładem follow-upu jest rzetelna, wspólna
   ewaluacja na prawdziwych danych z czasowymi podziałami: rozłączne seedy,
   bootstrap na poziomie modeli, warunki dopuszczenia (guardy) i ledger z
   łańcuchem hashy. Wkładem jest też negatywny wynik dla DASH przy równym
   budżecie modeli.

## 2. Protokół w skrócie

- 30 rozłącznych replikacji (różne seedy), stabilność liczona po parach
  replikacji, 95% CI z bootstrapu na poziomie modeli (B=2000).
- Metryki: Jaccard top-k (5/10/20), Spearman, Kendall, Jaccard grup cech
  pochodzących z tego samego źródła (k=3/5).
- Przebieg jest **dopuszczalny**, gdy przechodzi cztery testy:
  - dokładność lokalna SHAP;
  - niezdegenerowane atrybucje;
  - PR-AUC nie gorsze od baseline'u o więcej niż 0.01;
  - wierność usuwania cech: co najmniej 0.8 luki baseline'u.
- Silnik jest zamrożony (SHA-256 w MANIFEST.json), a każdy przebieg trafia do
  ledgera z łańcuchem hashy. Zbiór potwierdzający (ostatnie 15% czasu) nie
  został dotąd użyty.
- Model: XGBoost z protokołu (300 drzew, głębokość 4, lr 0.05). Jest mniejszy
  niż w pracy magisterskiej (5000 drzew).

## 3. Wyniki (dev, 30 replikacji)

### Synthetic (v0.2.0–v0.3.1)

| # | Metoda | J@5 | J@10 | Spearman | PR-AUC | Dopuszczalny |
|---|---|---|---|---|---|---|
| 3 | single_xgb | 0.585 | 0.821 | 0.965 | 0.370 | tak |
| 4 | class_weight | 0.576 | 0.803 | 0.956 | 0.342 | nie (PR-AUC) |
| 5 | seed_ensemble m=5 | 0.789 | 0.940 | 0.991 | 0.380 | tak |
| 6 | DASH K=10 (interventional) | 0.538 | 0.704 | 0.945 | 0.357 | nie (PR-AUC) |
| 7 | DASH K=10 (path) | 0.570 | 0.716 | 0.954 | 0.357 | nie (PR-AUC) |
| 8 | DASH K=30 (path) | 0.678 | 0.783 | 0.978 | 0.359 | nie (PR-AUC o 0.001) |

### IEEE-CIS (v0.4.0; 590 tys. transakcji, 440 cech)

| # | Metoda | J@5 | J@10 | J@20 | Spearman | PR-AUC | Dopuszczalny |
|---|---|---|---|---|---|---|---|
| 9 | single_xgb | 0.715 | 0.826 | 0.744 | 0.834 | 0.559 | tak |
| 10 | class_weight | 0.674 | 0.838 | 0.747 | 0.830 | 0.542 | nie (PR-AUC) |
| 11 | seed_ensemble m=5 | 0.810 | 0.882 | 0.837 | 0.943 | 0.562 | tak |
| 12 | DASH K=30 (path) | 0.978 | 0.933 | 0.884 | 0.961 | 0.582 | tak |
| 13 | seed_ensemble m=30 | 1.000 | 0.906 | 0.922 | 0.985 | 0.563 | tak |

### AMLworld HI-Small (v0.5.0; 3,9 mln przelewów, 0.08% prania, 30 cech)

| # | Metoda | J@5 | J@10 | J@20 | Spearman | Group J@5 | PR-AUC | Dopuszczalny |
|---|---|---|---|---|---|---|---|---|
| 14 | single_xgb | 0.694 | 0.786 | 0.921 | 0.960 | 0.779 | 0.527 | tak |
| 15 | class_weight | 0.810 | 0.800 | 0.887 | 0.967 | 1.000 | 0.321 | nie (PR-AUC, wierność) |
| 16 | seed_ensemble m=5 | 0.851 | 0.917 | 0.945 | 0.987 | 0.847 | 0.540 | tak |
| 17 | seed_ensemble m=30 | 0.978 | 1.000 | 0.954 | 0.997 | 0.978 | 0.543 | tak |
| 18 | DASH K=30 (path) | 0.800 | 0.916 | 0.931 | 0.985 | 0.880 | 0.510 | nie (PR-AUC) |

### Stabilność a liczba uśrednianych modeli m (#19–#26 plus punkty powyżej)

![Stabilność a m](figures/stability_vs_m.png)

| m | IEEE J@5 | IEEE J@10 | IEEE Spearman | AML J@5 | AML J@10 | AML Spearman |
|---|---|---|---|---|---|---|
| 1 | 0.715 | 0.826 | 0.834 | 0.694 | 0.786 | 0.960 |
| 2 | 0.763 | 0.826 | 0.893 | 0.771 | 0.815 | 0.975 |
| 3 | 0.826 | 0.872 | 0.917 | 0.833 | 0.868 | 0.981 |
| 5 | 0.810 | 0.882 | 0.943 | 0.851 | 0.917 | 0.987 |
| 10 | 0.841 | 0.933 | 0.965 | 0.936 | 0.965 | 0.993 |
| 20 | 0.957 | 0.908 | 0.979 | 0.938 | 1.000 | 0.996 |
| 30 | 1.000 | 0.906 | 0.985 | 0.978 | 1.000 | 0.997 |

Wszystkie przebiegi są dopuszczalne. Baseline na IEEE-CIS jest identyczny w
v0.4.0 i v0.5.0, więc punkty z obu wersji można porównywać.

### DASH − ensemble 30 seedów (post-hoc, ten sam bootstrap, poza ledgerem)

| Metryka | IEEE-CIS (#12 − #13) | AMLworld (#18 − #17) |
|---|---|---|
| Jaccard@5 | −0.022 [−0.065, 0.000] | −0.177 [−0.240, −0.099] |
| Jaccard@10 | +0.026 [−0.002, +0.061] | −0.084 [−0.098, −0.055] |
| Jaccard@20 | −0.038 [−0.067, −0.010] | −0.023 [−0.041, −0.009] |
| Spearman | −0.023 [−0.025, −0.021] | −0.012 [−0.013, −0.010] |
| Kendall | −0.061 [−0.066, −0.057] | −0.054 [−0.060, −0.049] |
| Czas na replikację (MacBook Air M2) | 66 min vs 5 min | 24 min vs 10 min |

Obie metody wskazują te same najważniejsze cechy: korelacja Spearmana
średnich ważności wynosi 0.95 na IEEE-CIS i 0.965 na AMLworld.

## 4. Liczba prób i zastrzeżenia

- **Liczba prób na zbiorze dev:** 9 (synthetic, wliczając v0.1.0), 10 (IEEE-CIS)
  i 10 (AMLworld). Na każdym prawdziwym zbiorze 4 z nich to punkty krzywej m, a 1 to `rank_intervals`. Żadna metoda nie była strojona pod te wyniki. Jedyna poprawka metody (max-t) powstała po teście na zbiorze syntetycznym (5 replikacji, tymczasowy ledger), przed pierwszym przebiegiem na prawdziwych danych. Mimo to
  wszystkie wnioski dotyczą zbioru dev i **nie przeszły jeszcze potwierdzenia**
  na zbiorze zatrzymanym. Uruchomienie potwierdzenia to decyzja człowieka.
- Porównania DASH − ensemble są post-hoc: liczone tą samą procedurą co w
  silniku, ale nie są wpisami w ledgerze.
- DASH to własna reimplementacja według preprintu (Caraker, Arnold i Rhoads
  2026), a nie kod autorów. Na zbiorze syntetycznym użyto zmniejszonej skali
  (K=10), a pełne K=30 dopiero od #8.
- Wynik DASH zależy od danych. Na IEEE-CIS jego dostrojone modele były lepsze od
  stałego modelu z protokołu (PR-AUC 0.582 vs 0.559). Na AMLworld i na
  zbiorze syntetycznym były gorsze. Część różnic w stabilności może więc
  wynikać z jakości modeli, a nie z doboru różnorodnych modeli.
- Jeden typ modelu (XGBoost z ustalonymi hiperparametrami), jeden sprzęt i
  TreeSHAP zależny od ścieżek drzew. Na AMLworld próbka do wyjaśnień
  zawiera tylko 11 przypadków prania na 10 000 wierszy, więc ważności opisują
  głównie transakcje legalne.
- AMLworld to dane syntetyczne o realistycznej strukturze. Ostatnie dni
  (11–18 września) usunięto: generator dopisuje tam brakujące elementy
  wzorców, przez co 59% transakcji to pranie.

## 5. Proponowane dalsze kroki

1. **Potwierdzenie** (decyzja człowieka): `--split confirm` dla single_xgb,
   seed_ensemble m=5 i m=30 na IEEE-CIS i AMLworld.
2. (zrobione: krzywa stabilności w zależności od m, #19–#26)
   (zrobione: przedziały rang przy m=10, #27–#28; do zrobienia: pokrycie a m, PB4)
3. **Tańsze uśrednianie:** jeden model z wieloma podpróbkami albo wyjaśnienia
   z mniejszej liczby drzew. Wszystkie te warianty trzeba porównywać z
   ensemble seedów przy tym samym koszcie.
4. **Rankingi na poziomie grup cech** i **niepewność rang**, np. przedziały
   dla pozycji cechy w rankingu. To luki wskazane w przeglądzie literatury,
   których nie zamyka samo uśrednianie.
5. Opcjonalnie: GPU (`device="cuda"`) do przyspieszenia. To zmiana protokołu
   i wymaga nowej wersji, zamrożenia i ponownego policzenia baseline'ów.
