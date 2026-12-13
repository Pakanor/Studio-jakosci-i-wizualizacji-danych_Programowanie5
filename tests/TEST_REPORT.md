# Raport testów

Data wykonania: 2026-12-12
Środowisko: Python 3.13.5 (venv), pandas 3.1.1, matplotlib 3.10.9, seaborn 0.13.2, Tk 8.6

Uruchomienie:

```bash
./venv/bin/python -m unittest discover -s tests -v
```

Wynik: **81 testów, wszystkie OK** (`test_session` 20, `test_cleaning_operations` 13,
`test_visualization` 27, `test_gui` 21). Testy GUI wymagają dostępnego displayu;
bez niego są pomijane (`skipTest`), pozostałe zawsze działają.

## Pliki testowe (`tests/test_data_files/`)

| Plik | Opis | Oczekiwany wynik |
| --- | --- | --- |
| `small_comma.csv` | 6 wierszy, separator `,`, kolumny `name,age,city,score`, braki i 1 pełny duplikat | 4 kolumny po wczytaniu; duplikat wykrywany |
| `small_semicolon.csv` | ten sam zestaw, separator `;` | 4 kolumny po wczytaniu |
| `messy.csv` | 6 wierszy, kolumny `id,name,score,age`: brak w `id` i `score`, pełny duplikat (wiersze 1 i 3), duplikat klucza `id=2`, `age=200`, `score=999` | profil: braki id=1, score=1, duplikaty=1; po dedup 5 wierszy; imputacja medianą score uzupełnia 1 brak; zakres age [0,120] → 1 naruszenie; outlier IQR w score → 1 |

## Minimalna macierz testów

| # | Scenariusz | Testy | Oczekiwany wynik | Wynik |
| --- | --- | --- | --- | --- |
| 1 | Separatory CSV `,` i `;` | `test_session.TestDataSession.test_from_csv_comma`, `test_from_csv_semicolon` | 4 rozpoznane kolumny w obu przypadkach | OK |
| 2 | Braki liczbowe i tekstowe — czyszczenie before/after + log | `test_session.TestCleaning.test_impute_median_numeric`, `test_impute_mode_text`, `test_impute_constant`, `test_drop_rows_with_missing`; `TestMessyFixtureFile.test_full_pipeline_on_messy_file` | braki przed/po we wpisie audit logu; braków 0 po imputacji | OK |
| 3 | Duplikaty (pełne i po kluczu) | `test_drop_exact_duplicates_removes_only_full_dups`, `TestMessyFixtureFile.test_drop_duplicates_by_key_keeps_first_per_id` | usunięte wyłącznie duplikaty, liczba rekordów zgodna z oczekiwaną | OK |
| 4 | Wartość poza zakresem — wykrycie bez modyfikacji | `test_range_violation_detects_and_does_not_modify`; jawne usunięcie: `test_cleaning_operations.TestRangeViolationRemoval` | raport 1 naruszenia, dane bez zmian; usunięcie dopiero po jawnej akcji | OK |
| 5 | Niepoprawna kolumna dla wykresu (GUI) | `test_visualization.TestChartFigures.test_histogram_text_column_blocked`, `test_histogram_constant_column_blocked`; `test_gui.TestGuiChartsAndExport.test_invalid_chart_column_blocked_and_keeps_previous` | operacja zablokowana komunikatem `ValueError`/dialogiem, poprzedni wykres zachowany, aplikacja działa | OK |
| 6 | Eksport plików i ponowny odczyt | `test_visualization.TestExport.test_save_png_and_pdf`, `test_save_svg`; `test_gui.TestGuiChartsAndExport.test_export_csv_is_reloadable`, `test_export_chart_png_and_pdf`, `test_export_report_contains_audit_entries` | CSV daje się wczytać z powrotem (te same kolumny/wiersze); PNG zaczyna się od sygnatury `\x89PNG`, PDF od `%PDF`, SVG zawiera `<svg` | OK |

## Dodatkowe pokrycie

- `test_session` — profil, niemutowalność `raw`, IQR (w tym kolumna stała),
  reset, eksport raportu, obsługa nieistniejącego/pustego pliku.
- `test_cleaning_operations` — `drop_range_violations`, outliery:
  usuń/przytnij/oznacz, odrzucanie czynników IQR ≤ 0 i kolumn tekstowych,
  pełny pipeline na `messy.csv`.
- `test_visualization` — wszystkie typy wykresów (tytuły i opisy osi),
  walidacja (stała kolumna, brak kolumny, zły `bins`, ciągła kolumna dla
  bara, ta sama kolumna dwukrotnie), dyspozytor `build_figure`, korelacja
  (macierz tylko numeryczna/zmienna, najsilniejsze pary, zastrzeżenie
  „korelacja nie oznacza przyczynowości”), brak mutacji sesji przez wykresy.
- `test_gui` — helpery podglądu/profilu/statystyk/audytu, ładowanie `;`,
  błędny plik nie zamyka aplikacji i nie gubi stanu, handlery czyszczenia
  przez GUI, osadzenie wykresu w `FigureCanvasTkAgg` z czyszczeniem
  poprzedniego płótna, dynamiczne kontrolki wg typu wykresu, eksporty.

## Artefakty wynikowe

- `output/cleaned.csv` (20 644 rekordy) i `output/audit_report.txt`
  — generowane: `./venv/bin/python src/clean_data.py data/california_housing_modified.csv`
- `output/charts/{before,after}/` — 5 wykresów × PNG+PDF (m.in. histogram,
  scatter, box, bar, heatmapa korelacji) oraz
  `output/charts/correlation_report.txt` (m.in. Latitude×Longitude r = −0,87
  i MedInc×MedHouseVal r = 0,64 po czyszczeniu)
  — generowane: `./venv/bin/python src/generate_charts.py`
