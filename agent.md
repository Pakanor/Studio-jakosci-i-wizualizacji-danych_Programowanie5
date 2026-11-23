# Programowanie V – Projekt 2: Studio jakości i wizualizacji danych

* **Zakres:** Laboratoria 6–9 (Pandas, Matplotlib, Seaborn i GUI)
* **Forma:** Projekt aplikacyjny
* **Technologia bazowa:** Python 3 + Tkinter / `ttk` (oraz `pandas`, `matplotlib`, `seaborn`)
* **Punktacja:** 100 pkt (próg zaliczenia: 50 pkt + działająca wersja uruchamialna)

---

## 1. Cel i kontekst projektu

Zaprojektuj aplikację desktopową z GUI, która prowadzi użytkownika od wczytania pliku CSV, przez diagnozę i czyszczenie danych, aż do interaktywnej wizualizacji i eksportu wyników. 

**Kluczowa zasada:** Aplikacja musi zapewniać pełną transparentność operacji (ślad zmian / audit log). Użytkownik musi widzieć, które operacje i w jakim stopniu zmieniły zbiór danych, zamiast otrzymywać wyłącznie wynikowy plik bez uzasadnienia.

* **Zbiór referencyjny:** Zmodyfikowana wersja *California Housing* (zawierająca braki danych, duplikaty, wartości poza zakresem oraz obserwacje odstające).
* **Uniwersalność:** Aplikacja musi poprawnie obsługiwać dowolny inny poprawny strukturalnie plik CSV.

---

## 2. Wymagania funkcjonalne

1. **Wczytywanie danych (CSV):**
   * Wybór pliku z dysku przez GUI.
   * Obsługa separatorów: co najmniej przecinek (`,`) i średnik (`;`).
   * Kontrolowana obsługa błędów kodowania, pustego pliku lub wadliwych wierszy (aplikacja nie może się zawieszać).
   * Podgląd wczytanych danych w interfejsie.

2. **Profilowanie danych:**
   * Liczba rekordów i kolumn.
   * Typy danych poszczególnych kolumn (`dtypes`).
   * Statystyki opisowe.
   * Liczba oraz procent brakujących wartości (`NaN`) dla każdej kolumny.
   * Liczba pełnych duplikatów.
   * Liczba wartości unikalnych.

3. **Reguły jakości danych:**
   * Możliwość zdefiniowania przez użytkownika zakresu poprawnych wartości (min/max) dla co najmniej jednej wybranej kolumny.
   * Wykrywanie obserwacji odstających (outlierów) metodą IQR lub inną udokumentowaną metodą.
   * *Zasada analizy:* Aplikacja nie może automatycznie usuwać wszystkich outlierów bez pokazania reguły i liczby dotkniętych rekordów. Użytkownik decyduje, czy je oznaczyć, przyciąć (clipping), usunąć, czy pozostawić.

4. **Czyszczenie danych:**
   * Usuwanie duplikatów (pełnych lub po wskazanym kluczu).
   * Co najmniej dwie strategie obsługi braków danych (np. usunięcie wierszy/kolumn vs imputacja średnią/medianą/dominantą/stałą).
   * Obsługa wartości błędnych / spoza zdefiniowanego zakresu.
   * Oznaczanie lub obsługa outlierów.

5. **Ślad zmian (Audit Log) i zarządzanie sesją:**
   * Raportowanie liczby rekordów dotkniętych każdą operacją (stan *before/after*, parametry operacji, znacznik czasu).
   * Możliwość przywrócenia danych surowych (`reset`) w dowolnym momencie bez konieczności ponownego uruchamiania programu.
   * Eksport raportu zmian.

6. **Wizualizacje:**
   * Cztery wymagane typy wykresów: **histogram**, **wykres punktowy (scatter plot)**, **wykres pudełkowy (box plot)** oraz **wykres słupkowy (bar plot)**.
   * Walidacja i dynamiczny dobór kolumn zgodny z wybranym typem wykresu (blokowanie niepoprawnych kombinacji z czytelnym komunikatem dla użytkownika).
   * Każdy wykres musi posiadać czytelny tytuł oraz opisy osi.
   * Wsparcie dla analizy korelacji.

7. **GUI i eksport:**
   * Spójny przepływ pracy: wybór pliku $\rightarrow$ konfiguracja czyszczenia/reguł $\rightarrow$ dobór kolumn i typu wykresu $\rightarrow$ podgląd $\rightarrow$ eksport.
   * Dynamiczne odświeżanie list kolumn po wczytaniu nowego zbioru lub zmianie struktury danych.
   * Osadzenie wykresu bezpośrednio w oknie aplikacji (`FigureCanvasTkAgg`) z poprawnym czyszczeniem poprzedniego płótna przy przerysowaniu.
   * Zapis oczyszczonego zbioru do pliku `.csv`.
   * Zapis wygenerowanego wykresu do formatu `.png` oraz co najmniej jednego formatu wektorowego (`.pdf` lub `.svg`).

---

## 3. Wymagania architektoniczne i jakość kodu

* **Separacja warstw (Model–View):** Logika przetwarzania danych i stan sesji (`DataSession`) muszą być całkowicie oddzielone od warstwy GUI (`Tkinter`).
* **Brak ukrytego stanu globalnego:** Zabronione jest używanie niekontrolowanych zmiennych globalnych.
* **Niemutowalność danych surowych:** Dane surowe (`raw`) muszą być przechowywane w nienaruszonej formie; wszystkie operacje wykonywane są na głębokiej kopii (`current`).
* **Czysty kod:** Małe, wyspecjalizowane funkcje, sensowne nazewnictwo, adnotacje typów (*type hints*).
* **Obsługa wyjątków i walidacja:** Aplikacja musi gracefully obsługiwać: błędny plik, puste dane, zły typ kolumny, brak wyboru w kontrolkach, błąd zapisu na dysk oraz niepoprawne parametry reguł (z komunikatami wskazującymi użytkownikowi rozwiązanie).

---

## 4. Kod referencyjny (wzorzec architektury)

Poniższy szkielet demonstruje wymagany podział odpowiedzialności (zwracanie obiektu `matplotlib.figure.Figure` z funkcji wizualizacji oraz enkapsulację stanu w klasie `DataSession`):

```python
from dataclasses import dataclass, field
from pathlib import Path
import pandas as pd
from matplotlib.figure import Figure

@dataclass
class DataSession:
    raw: pd.DataFrame
    current: pd.DataFrame = field(init=False)
    audit_log: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.current = self.raw.copy(deep=True)

    @classmethod
    def from_csv(cls, path: Path) -> "DataSession":
        # sep=None korzysta z mechanizmu wykrywania separatora silnika Python
        frame = pd.read_csv(path, sep=None, engine="python")
        if frame.empty:
            raise ValueError("Plik nie zawiera rekordów")
        return cls(frame)

    def profile(self) -> pd.DataFrame:
        return pd.DataFrame({
            "dtype": self.current.dtypes.astype(str),
            "missing": self.current.isna().sum(),
            "missing_pct": self.current.isna().mean().mul(100).round(2),
            "unique": self.current.nunique(dropna=True),
        })

    def drop_exact_duplicates(self) -> int:
        before = len(self.current)
        self.current = self.current.drop_duplicates().copy()
        removed = before - len(self.current)
        self.audit_log.append(f"Usunięto pełne duplikaty: {removed}")
        return removed

    def iqr_mask(self, column: str, factor: float = 1.5) -> pd.Series:
        values = pd.to_numeric(self.current[column], errors="coerce")
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            return pd.Series(False, index=self.current.index)
        return (values < q1 - factor * iqr) | (values > q3 + factor * iqr)

    def reset(self) -> None:
        self.current = self.raw.copy(deep=True)
        self.audit_log.append("Przywrócono dane surowe")

def histogram_figure(session: DataSession, column: str) -> Figure:
    data = pd.to_numeric(session.current[column], errors="coerce").dropna()
    if data.empty:
        raise ValueError("Wybrana kolumna nie zawiera danych liczbowych")
    fig = Figure(figsize=(7, 4), dpi=100)
    ax = fig.add_subplot()
    ax.hist(data, bins="auto", edgecolor="white")
    ax.set(title=f"Rozkład: {column}", xlabel=column, ylabel="Liczba rekordów")
    fig.tight_layout()
    return fig
```

### Elementy do rozbudowy względem szkieletu:
* Dodanie strategii imputacji/usuwania braków oraz reguł walidacji zakresów.
* Rozbudowa `audit_log` o szczegółowe metadane (parametry, czas, liczba rekordów przed/po) oraz metodę eksportu raportu.
* Implementacja generatorów `Figure` dla `scatter`, `box` i `bar` plot wraz z walidacją typów kolumn.
* Implementacja warstwy GUI (`Tkinter`/`ttk`) osadzającej `Figure` przez `FigureCanvasTkAgg`.

---

## 5. Harmonogram i kamienie milowe

| Etap | Zakres prac | Oczekiwany rezultat | Kryterium akceptacji |
| :--- | :--- | :--- | :--- |
| **Lab. 6** | Pandas, profil danych, identyfikacja problemów, pipeline czyszczenia. | Skrypt/notebook generujący raport przed/po oraz `cleaned.csv`. | Wykrywanie problemów; brak modyfikacji niepowiązanych kolumn; powtarzalność. |
| **Lab. 7** | Matplotlib i Seaborn, 4 typy wykresów, analiza korelacji. | Zestaw wykresów przed/po + funkcje budujące wykresy na podstawie parametrów. | Walidacja typów kolumn; czytelne opisy osi/tytuły; brak mylenia korelacji z przyczynowością. |
| **Lab. 8** | Tkinter/ttk, zarządzanie stanem sesji (`DataSession`), profil w GUI. | GUI ładujące CSV, wyświetlające profil i pozwalające wybierać kolumny. | Błędny plik nie zamyka aplikacji; dynamiczne odświeżanie kontrolek; brak globali. |
| **Lab. 9** | Osadzenie wykresów w GUI, eksport, testy, dokumentacja. | Kompletna aplikacja, `cleaned.csv`, raport zmian, wykresy, `README.md`. | Zgodność z instrukcją `README`; zaliczenie macierzy testów; odtwarzalność wyników. |

---

## 6. Minimalna macierz testów (wymagana do weryfikacji)

1. **Separatory CSV:** Wczytanie małych plików testowych z `,` oraz `;` $\rightarrow$ poprawna liczba rozpoznanych kolumn.
2. **Braki liczbowe i tekstowe:** Zastosowanie strategii czyszczenia $\rightarrow$ weryfikacja na małym, kontrolowanym `DataFrame` (porównanie *before/after* i wpis w logu).
3. **Duplikaty:** Test na kontrolowanej parze zduplikowanych rekordów $\rightarrow$ usunięcie wyłącznie pełnych duplikatów (lub po wskazanym kluczu).
4. **Wartość poza zakresem:** Zdefiniowanie reguły min/max $\rightarrow$ system wykrywa rekord, ale nie modyfikuje danych bez jawnej akcji użytkownika.
5. **Niepoprawna kolumna dla wykresu:** Próba wygenerowania wykresu na kolumnie stałej lub o złym typie (np. tekstowej dla histogramu) $\rightarrow$ operacja zablokowana z czytelnym komunikatem w GUI.
6. **Eksport plików:** Zapisany plik CSV daje się ponownie wczytać do aplikacji, a wyeksportowane pliki PNG oraz PDF/SVG poprawnie się otwierają.

---

## 7. Kryteria oceny (100 pkt)

* **Wczytywanie i profil danych (15 pkt):** Różne separatory, obsługa błędów, podgląd tabeli, kompletny profil (6 elementów po 2 pkt + 3 pkt za odporność wczytywania).
* **Czyszczenie i ślad zmian (25 pkt):** Strategie braków (6 pkt), duplikaty (4 pkt), reguły zakresu (4 pkt), outliery (4 pkt), raport zmian *before/after* (5 pkt), reset sesji (2 pkt).
* **Wizualizacje i interpretacja (15 pkt):** 4 typy wykresów (po 3 pkt), analiza korelacji (2 pkt), jakość opisów i poprawna interpretacja (1 pkt).
* **GUI i eksport (15 pkt):** Spójny przepływ od początku do końca, dynamiczne listy kolumn, osadzony wykres, zapis CSV i grafik, informowanie o stanie operacji.
* **Architektura i jakość kodu (10 pkt):** Oddzielenie modelu sesji od GUI, małe funkcje, brak zmiennych globalnych, operacje na kopiach, typowanie i nazewnictwo.
* **Walidacja i obsługa błędów (8 pkt):** 6 scenariuszy błędów po 1 pkt (błędny plik, puste dane, zły typ kolumny, brak wyboru, błąd zapisu, błędne parametry reguły) + 2 pkt za komunikaty wskazujące rozwiązanie.
* **Testy (5 pkt):** Automatyczne testy jednostkowe logiki profilu/czyszczenia na małych `DataFrame` (3 pkt) + udokumentowane testy GUI (1 pkt) i ponownego odczytu eksportu (1 pkt).
* **Dokumentacja, proces i obrona (7 pkt):** Dokumentacja `README` i opis reguł (3 pkt), historia pracy/repozytorium (2 pkt), obrona i modyfikacja kodu na żywo (2 pkt).

---

## 8. Wymagany pakiet do oddania (Deliverables)

* **Kod źródłowy:** Uporządkowana struktura katalogów (bez folderu `venv` i dużych plików binarnych).
* **`README.md`:** Cel projektu, wymagania, instrukcja instalacji i uruchomienia, opis obsługiwanych funkcji, znane ograniczenia, autorzy (oraz podział pracy w przypadku zespołu 2-osobowego) i jawna lista wykorzystanych bibliotek/narzędzi AI.
* **Zależności:** Plik `requirements.txt` lub `pyproject.toml`.
* **Zestaw testowy:** Co najmniej 3 reprezentatywne pliki testowe wraz z opisem oczekiwanego wyniku oraz krótki raport z testów.
* **Artefakty wynikowe:** Przykładowy wygenerowany plik `cleaned.csv`, wyeksportowany raport zmian oraz co najmniej 2 wyeksportowane wykresy (w tym format wektorowy).
* **Historia pracy:** Repozytorium Git z historią commitów (lub równoważny dziennik zmian).