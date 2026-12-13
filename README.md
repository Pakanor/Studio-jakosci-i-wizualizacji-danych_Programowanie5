# Studio jakości i wizualizacji danych

Aplikacja desktopowa (Python + Tkinter/`ttk`, pandas, matplotlib, seaborn)
prowadząca użytkownika od wczytania pliku CSV, przez profilowanie,
czyszczenie i wizualizację, aż do eksportu oczyszczonego zbioru, wykresu
oraz raportu zmian. Każda operacja jest raportowana w **dzienniku zmian
(audit log)** — widać liczbę rekordów przed/po, parametry operacji i czas;
dane surowe zawsze da się przywrócić jednym kliknięciem (reset).

## Funkcje

- **Wczytywanie CSV**: wybór pliku z dysku, separatory `,` i `;`
  (autowykrywanie), kontrolowane błędy kodowania/pustego pliku — błędny
  plik pokazuje komunikat i nie zamyka aplikacji.
- **Profil danych**: liczba rekordów i kolumn, `dtypes`, braki (liczba
  i %) per kolumna, pełne duplikaty, wartości unikalne oraz statystyki
  opisowe kolumn numerycznych.
- **Czyszczenie** (wybór kolumny w GUI):
  - duplikaty pełne albo po wskazanym kluczu,
  - braki: usunięcie wierszy albo imputacja medianą / dominantą / stałą,
  - reguła zakresu `min/max`: raport naruszeń albo jawne usunięcie
    rekordów poza zakresem,
  - outliery IQR: wykrycie, oznaczenie nowej kolumną logiczną, przycięcie
    (clipping) do granic IQR albo usunięcie — decyzja zawsze należy do
    użytkownika, nic nie jest kasowane automatycznie.
- **Wizualizacje**: histogram, wykres punktowy (scatter, z adnotacją
  r Pearsona), pudełkowy (box, opcjonalnie grupowany), słupkowy
  (liczebności kategorii lub średnia wg kategorii) oraz heatmapa macierzy
  korelacji Pearsona. Listy kolumn dopasowują się do typu wykresu;
  niepoprawne kombinacje (np. kolumna tekstowa dla histogramu, kolumna
  stała) są blokowane czytelnym komunikatem, poprzedni wykres zostaje.
  Wykres jest osadzony w GUI (`FigureCanvasTkAgg`) i poprawnie
  zastępowany przy przerysowaniu.
- **Eksport**: oczyszczony zbiór `.csv` (ponownie wczytywalny), wykres
  `.png` i `.pdf`, raport zmian `.txt`.

## Wymagania i instalacja

Wymaga Pythona 3.11+ z Tkinterem (na Linuksie bywa w pakiecie systemowym
`python3-tk`). Instalacja w wirtualnym środowisku:

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Zależności (pinowane w `requirements.txt`): pandas 3.1.1,
matplotlib 3.10.9, seaborn 0.13.2 (scikit-learn 1.9.1 jest obecny
w pinowanym środowisku, kod aplikacji go nie importuje).

## Uruchomienie

Aplikacja GUI (zalecany start — z katalogu głównego projektu):

```bash
./venv/bin/python src/main.py
```

Skrypty wsadowe (bez GUI, odtwarzają artefakty w `output/`):

```bash
./venv/bin/python src/clean_data.py data/california_housing_modified.csv
./venv/bin/python src/generate_charts.py
```

Testy jednostkowe (GUI testowane automatycznie przy dostępnym displayu):

```bash
./venv/bin/python -m unittest discover -s tests -v
```

## Przepływ pracy w GUI

1. **Wczytaj plik CSV** (przycisk u góry) → podgląd i profil odświeżają się.
2. Zakładka **Profil**: sprawdź braki, duplikaty, statystyki.
3. Zakładka **Czyszczenie**: wybierz kolumnę i strategię; wynik każdej
   operacji widać na pasku statusu i w zakładce **Dziennik zmian**.
   Przycisk **Przywróć dane surowe** cofa wszystkie zmiany sesji.
4. Zakładka **Wizualizacja**: wybierz typ i kolumny → **Pokaż wykres** →
   zapisz PNG/PDF.
5. Eksport: **Eksportuj CSV** / **Eksportuj raport zmian** (góra okna).

## Struktura projektu

```
data/                  zbiór referencyjny (California Housing, zmodyfikowany)
src/
  session.py           DataSession: raw/current, profil, audit log, reset, eksport raportu
  cleaning.py          operacje czyszczenia (duplikaty, braki, zakres, outliery)
  visualization.py     funkcje Figure: histogram/scatter/box/bar/korelacja + walidacja
  gui.py               warstwa Tkinter/ttk (cienkie wywołania session/cleaning)
  main.py              punkt wejścia GUI
  clean_data.py        CLI: pipeline czyszczenia -> output/cleaned.csv + audit_report.txt
  generate_charts.py   CLI: wykresy przed/po -> output/charts/ + raport korelacji
tests/                 testy unittest + pliki testowe (patrz tests/TEST_REPORT.md)
output/                artefakty: cleaned.csv, audit_report.txt, charts/ (generowane)
```

Logika przetwarzania (`session.py`, `cleaning.py`, `visualization.py`) jest
całkowicie niezależna od GUI: funkcje wizualizacji zwracają obiekty
`matplotlib.figure.Figure`, a GUI jedynie je osadza. Dane surowe (`raw`)
nigdy nie są modyfikowane — operacje działają na kopii (`current`), bez
zmiennych globalnych. Wygenerowane wykresy (`output/charts/`, `*.png/pdf/svg`)
są w `.gitignore` i odtwarza je `generate_charts.py`.

## Przykładowe wyniki (California Housing)

`data/california_housing_modified.csv` (20 670 rekordów) po czyszczeniu:
20 644 rekordy (26 pełnych duplikatów usuniętych, braki uzupełnione
medianą) — patrz `output/cleaned.csv` i `output/audit_report.txt`.
Najsilniejsze korelacje Pearsona po czyszczeniu

- `Latitude × Longitude`: r = −0,87 (silna, ujemna),
- `MedInc × MedHouseVal`: r = 0,64 (umiarkowana, dodatnia),
- `HouseAge × Population`: r = −0,28 (słaba, ujemna).

Korelacja **nie oznacza przyczynowości** — współczynnik Pearsona opisuje
wyłącznie współzmienność liniową i jest wrażliwy na outliery; interpretację
należy łączyć z wykresem punktowym.

## Znane ograniczenia

- Podgląd w GUI pokazuje pierwsze 100 rekordów bieżącego zbioru.
- Wykres słupkowy pokazuje maksymalnie 30 kategorii; grupowanie boxplota
  i średnich ogranicza się do 50 kategorii (inaczej komunikat o pogrupowaniu
  danych) — kolumny ciągłe należy np. przedzielić na przedziały.
- Korelacja liczona jest metodą Pearsona (zależność liniowa) na kolumnach
  numerycznych o zmiennych wartościach.
- Eksport wykresu z GUI zapisuje aktualnie wyświetlaną figurę.

## Autorzy i narzędzia

Projekt indywidualny: Robert.

Wykorzystane biblioteki: pandas, matplotlib, seaborn (oraz Tkinter/ttk
z biblioteki standardowej). Kod był tworzony z pomocą asystenta AI;

