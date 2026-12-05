# HANDOFF: kontynuacja projektu shapstab na innym komputerze

Stan na 2026-12-06, przeniesione z MacBooka Air M2 (8 GB RAM) na PC z Windows
(i3-8350K, 16 GB RAM, GTX 1070 8 GB).

Agent (Claude Code), który to czyta: najpierw przeczytaj `CLAUDE.md` (reguły,
obowiązują bezwzględnie), potem `shapstab/README.md` (protokół i wyniki), potem
ten plik do końca. Komunikuj się z użytkownikiem po polsku.

## 1. Instalacja (Windows, PowerShell)

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
# nowe okno PowerShell, potem w katalogu projektu:
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe xgboost==3.2.0 shap==0.51.0 scikit-learn==1.9.1 pandas==3.1.2 numpy==2.5.5 scipy==1.18.1 numba==0.68.1 pytest==9.2.0
.venv\Scripts\python.exe -m pytest -q tests
.venv\Scripts\python.exe -m shapstab verify
```

Oczekiwane: wszystkie testy przechodzą, a `verify` pisze
`OK: engine matches MANIFEST.json and ledger chain is intact`.
Dane są w `data/raw/` (IEEE-CIS i AMLworld HI-Small). Nie ma ich w git, a
spakowano je razem z projektem.

Zasilanie: w Ustawieniach → System → Zasilanie ustaw uśpienie na „Nigdy” na
czas długich przebiegów (na Windows nie ma `caffeinate`).

## 2. Gałęzie

- `followup/stability-engine`: główna gałąź follow-upu, protokół v0.4.0
  zamrożony, ledger #0–#12. Ta gałąź jest wybrana po rozpakowaniu.
- `followup/amlworld` (commit e61ab30): szkic adaptera AMLworld, protokół
  0.5.0 **niezamrożony**. Testowany tylko na wycinkach do 1 mln wierszy.
- Na GitHub (origin) wypchnięte jest tylko do fd41f5e. Późniejsze commity są
  tylko lokalnie. Push tylko na wyraźną prośbę użytkownika.

## 3. Wyniki dotychczas (dev, 30 replikacji)

IEEE-CIS (v0.4.0):

| # | Metoda | J@5 | J@10 | J@20 | Spearman | PR-AUC | Dopuszczalny |
|---|---|---|---|---|---|---|---|
| 9 | single_xgb | 0.715 | 0.826 | 0.744 | 0.834 | 0.559 | tak |
| 10 | single_xgb class_weight | 0.674 | 0.838 | 0.747 | 0.830 | 0.542 | nie |
| 11 | seed_ensemble m=5 | 0.810 | 0.882 | 0.837 | 0.943 | 0.562 | tak |
| 12 | dash K=30 path | 0.978 | 0.933 | 0.884 | 0.961 | 0.582 | tak |

Wyniki syntetyczne i interpretacja: `shapstab/README.md`.

**Przebieg w toku w chwili pakowania:** `seed_ensemble m=30` na IEEE-CIS
(porównanie z DASH przy podobnym budżecie) liczył się na Macu. Jeśli w
`results/ledger.jsonl` nie ma wpisu #13 z `seed_ensemble` i `m=30`, ten wynik
nie dotarł. Wtedy uruchom go tutaj, po zmierzeniu czasu (patrz punkt 5):

```powershell
.venv\Scripts\python.exe -u -m shapstab run --dataset ieee_cis --method seed_ensemble --param m=30
```

## 4. Następne kroki (plan zatwierdzony przez użytkownika)

1. Wynik ensemble m=30 vs DASH (#12): porównać, dopisać do README i
   zacommitować. Pytanie: czy przewaga DASH to różnorodność modeli, czy tylko
   budżet / jakość modeli.
2. Scalić `followup/amlworld` do `followup/stability-engine`. Uruchomić test
   adaptera na pełnym pliku (~3 GB RAM, kilkadziesiąt sekund). Pokazać
   użytkownikowi diff silnika i **poprosić o zgodę** na zamrożenie v0.5.0
   (`python -m shapstab freeze --note "..."`). Zamrożenie robi się tylko za
   wyraźną zgodą użytkownika.
3. Przebiegi na AMLworld: single_xgb, class_weight, seed_ensemble m=5, potem
   DASH (najpierw zmierzyć czas jednej replikacji).
4. Podsumowanie całości (synthetic, IEEE-CIS, AMLworld) z liczbą prób
   (`dev_trial_number`) i zastrzeżeniami.

## 5. Zasady pracy (od użytkownika)

- Użytkownik nie toleruje straconych godzin obliczeń. Przed każdym długim
  przebiegiem zmierz czas (np. jedna replikacja lub dane z podobnego wpisu w
  `results/runs/*.json`, pole `fit_seconds`), podaj szacunek i ustaw twardy
  limit czasu. Wyniki zapisują się dopiero na końcu przebiegu: przerwanie
  oznacza utratę całości.
- Uruchamiaj z `python -u` (inaczej log postępu nie jest widoczny).
- Dotychczasowe czasy (MacBook Air M2, `n_jobs=4`): single_xgb na IEEE-CIS
  ~8–10 s na model z SHAP; seed_ensemble m=30 ~255 s na replikację; DASH K=30
  ~66 min na replikację (34,5 h całość).
- i3-8350K ma 4 rdzenie bez HT, a rdzenie M2 są szybsze. Na CPU spodziewaj się
  przebiegów raczej **wolniejszych** (~1,5–2×) niż na Macu. Zysk to 16 GB RAM i
  brak dławienia i trybu oszczędzania baterii.
- GPU (GTX 1070) mogłoby wielokrotnie przyspieszyć XGBoost i SHAP
  (`device="cuda"`), ale to **zmiana protokołu** (`XGB_PARAMS` w
  `shapstab/engine/config.py` i kod w `engine/`). Wymaga decyzji użytkownika,
  nowej wersji, zamrożenia i ponownego policzenia baseline'ów. Nie rób tego
  samodzielnie, możesz to zaproponować.
- Wyniki na Windows mogą minimalnie różnić się od wyników z Maca (inny CPU i
  system). Każdy przebieg liczy własny baseline, więc porównania w obrębie
  przebiegu pozostają poprawne.
