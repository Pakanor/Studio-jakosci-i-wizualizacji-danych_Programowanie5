
from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

try:
    from .session import DataSession
except ImportError:
    from session import DataSession

__all__ = [
    "ChartType",
    "SessionOrFrame",
    "frame_of",
    "numeric_columns",
    "categorical_columns",
    "histogram_figure",
    "scatter_figure",
    "box_figure",
    "bar_figure",
    "correlation_matrix",
    "strongest_correlations",
    "correlation_figure",
    "correlation_interpretation",
    "build_figure",
    "save_figure",
    "export_figure",
]

ChartType = Literal["histogram", "scatter", "box", "bar", "correlation"]
SessionOrFrame = DataSession | pd.DataFrame

_SUPPORTED_SUFFIXES = (".png", ".pdf", ".svg")
_MAX_BAR_CATEGORIES = 30
_MAX_GROUP_CATEGORIES = 50


_STRENGTH_LABELS: tuple[tuple[float, str], ...] = (
    (0.7, "silna"),
    (0.4, "umiarkowana"),
    (0.2, "słaba"),
    (0.0, "znikoma"),
)


def frame_of(source: SessionOrFrame) -> pd.DataFrame:
    if isinstance(source, DataSession):
        return source.current
    if isinstance(source, pd.DataFrame):
        return source
    raise TypeError(
        "Oczekiwano DataSession lub pd.DataFrame, "
        f"otrzymano {type(source).__name__}."
    )


def _series_kind(series: pd.Series) -> str:
    if int(series.notna().sum()) == 0:
        return "empty"
    if pd.api.types.is_bool_dtype(series):
        return "categorical"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    converted = pd.to_numeric(series, errors="coerce")
    non_null = int(series.notna().sum())
    if non_null > 0 and int(converted.notna().sum()) >= 0.9 * non_null:
        return "numeric"
    return "categorical"


def numeric_columns(source: SessionOrFrame) -> list[str]:
    frame = frame_of(source)
    return [c for c in frame.columns if _series_kind(frame[c]) == "numeric"]


def categorical_columns(source: SessionOrFrame) -> list[str]:
    frame = frame_of(source)
    return [c for c in frame.columns if _series_kind(frame[c]) == "categorical"]


def _require_column(frame: pd.DataFrame, column: str) -> None:
    if column not in frame.columns:
        available = ", ".join(str(c) for c in frame.columns) or "(brak kolumn)"
        raise ValueError(
            f"Kolumna '{column}' nie istnieje w danych. "
            f"Wybierz jedną z dostępnych kolumn: {available}."
        )


def _numeric_values(
    frame: pd.DataFrame,
    column: str,
    *,
    min_points: int = 2,
    require_variability: bool = True,
) -> pd.Series:
    _require_column(frame, column)
    values = pd.to_numeric(frame[column], errors="coerce").dropna()
    if values.empty:
        raise ValueError(
            f"Kolumna '{column}' nie zawiera danych liczbowych "
            f"(typ: {frame[column].dtype}). Wybierz kolumnę numeryczną, "
            "np. z listy kolumn numerycznych."
        )
    if len(values) < min_points:
        raise ValueError(
            f"Kolumna '{column}' ma za mało poprawnych wartości liczbowych "
            f"({len(values)}; wymagane co najmniej {min_points}). "
            "Wybierz inną kolumnę albo uzupełnij braki przed rysowaniem wykresu."
        )
    if require_variability and values.nunique() < 2:
        raise ValueError(
            f"Kolumna '{column}' jest stała (wszystkie wartości są równe "
            f"{values.iloc[0]}), więc wykres jest niewykonalny. "
            "Wybierz kolumnę o co najmniej dwóch różnych wartościach."
        )
    return values


def _categorical_values(
    frame: pd.DataFrame, column: str, *, max_unique: int | None = None
) -> pd.Series:
    _require_column(frame, column)
    values = frame[column].dropna()
    if values.empty:
        raise ValueError(
            f"Kolumna '{column}' nie zawiera żadnych wartości (wszystkie braki). "
            "Wybierz inną kolumnę albo uzupełnij braki przed rysowaniem wykresu."
        )
    if max_unique is not None and values.nunique() > max_unique:
        raise ValueError(
            f"Kolumna '{column}' ma {values.nunique()} różnych wartości "
            f"(limit: {max_unique}), więc wykres byłby nieczytelny. "
            "Wybierz kolumnę o mniejszej liczbie kategorii albo pogrupuj "
            "wartości (np. przedziały pd.cut) przed rysowaniem wykresu."
        )
    return values


def _rotate_x_labels(ax, max_categories: int = 8) -> None:
    labels = [tick.get_text() for tick in ax.get_xticklabels()]
    if len(labels) > max_categories or any(len(label) > 12 for label in labels):
        for label in ax.get_xticklabels():
            label.set_rotation(45)
            label.set_ha("right")


def histogram_figure(
    source: SessionOrFrame, column: str, bins: int | str = 30
) -> Figure:
    if isinstance(bins, int) and bins <= 0:
        raise ValueError(
            f"Parametr bins musi być dodatnią liczbą całkowitą, otrzymano: {bins}."
        )
    frame = frame_of(source)
    values = _numeric_values(frame, column)

    fig = Figure(figsize=(7, 4), dpi=100)
    ax = fig.add_subplot(1, 1, 1)
    sns.histplot(values, bins=bins, edgecolor="white", ax=ax)
    ax.set_title(f"Histogram: {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Liczba rekordów")
    fig.tight_layout()
    return fig


def scatter_figure(
    source: SessionOrFrame, x_column: str, y_column: str
) -> Figure:
    if x_column == y_column:
        raise ValueError(
            "Wykres punktowy wymaga dwóch różnych kolumn — "
            f"wybrano dwukrotnie '{x_column}'. Wybierz inną kolumnę dla osi X lub Y."
        )
    frame = frame_of(source)
    plot = pd.DataFrame(
        {
            "x": _numeric_values(frame, x_column),
            "y": _numeric_values(frame, y_column),
        }
    ).dropna()
    if len(plot) < 2:
        raise ValueError(
            "Brak co najmniej dwóch rekordów z kompletem wartości liczbowych "
            f"dla pary ('{x_column}', '{y_column}'). Wybierz inne kolumny "
            "albo uzupełnij braki przed rysowaniem wykresu."
        )

    r_value = float(plot["x"].corr(plot["y"], method="pearson"))
    fig = Figure(figsize=(7, 4.5), dpi=100)
    ax = fig.add_subplot(1, 1, 1)
    sns.scatterplot(data=plot, x="x", y="y", alpha=0.6, ax=ax)
    ax.set_title(f"Wykres punktowy: {y_column} względem {x_column}")
    ax.set_xlabel(x_column)
    ax.set_ylabel(y_column)
    if pd.notna(r_value):
        ax.text(
            0.02,
            0.98,
            f"r Pearsona = {r_value:.2f}  (n = {len(plot)})",
            transform=ax.transAxes,
            va="top",
            ha="left",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.8},
        )
    fig.tight_layout()
    return fig


def box_figure(
    source: SessionOrFrame, column: str, by: str | None = None
) -> Figure:
    frame = frame_of(source)
    _numeric_values(frame, column)

    fig = Figure(figsize=(7, 4), dpi=100)
    ax = fig.add_subplot(1, 1, 1)
    if by is None:
        values = _numeric_values(frame, column)
        sns.boxplot(y=values, ax=ax)
        ax.set_title(f"Wykres pudełkowy: {column}")
        ax.set_xlabel("")
        ax.set_ylabel(column)
    else:
        if by == column:
            raise ValueError(
                "Grupowanie wykresu pudełkowego nie może używać tej samej "
                f"kolumny ('{column}') jako zmiennej mierzonej i grupującej. "
                "Wybierz inną kolumnę grupującą albo usuń grupowanie."
            )
        _categorical_values(frame, by, max_unique=_MAX_GROUP_CATEGORIES)
        plot = frame[[by, column]].copy()
        plot[column] = pd.to_numeric(plot[column], errors="coerce")
        plot = plot.dropna()
        if plot.empty:
            raise ValueError(
                f"Brak kompletnych par wartości dla kolumn ('{by}', '{column}'). "
                "Wybierz inne kolumny albo uzupełnij braki przed rysowaniem wykresu."
            )
        sns.boxplot(data=plot, x=by, y=column, ax=ax)
        ax.set_title(f"Wykres pudełkowy: {column} wg {by}")
        ax.set_xlabel(by)
        ax.set_ylabel(column)
        _rotate_x_labels(ax)
    fig.tight_layout()
    return fig


def bar_figure(
    source: SessionOrFrame, column: str, value_column: str | None = None
) -> Figure:
    frame = frame_of(source)
    _require_column(frame, column)

    if value_column is None:
        kind = _series_kind(frame[column])
        n_unique = int(frame[column].nunique(dropna=True))
        if kind == "numeric" and n_unique > _MAX_BAR_CATEGORIES:
            raise ValueError(
                f"Kolumna '{column}' jest numeryczna i ma {n_unique} różnych "
                "wartości, więc nie nadaje się do wykresu słupkowego liczby "
                "rekordów. Wybierz kolumnę kategorialną albo podaj "
                "value_column=... (np. średnia wg kategorii). Do rozkładu "
                "kolumny numerycznej użyj histogramu."
            )
        counts = _categorical_values(frame, column).value_counts()
        if len(counts) > _MAX_BAR_CATEGORIES:
            counts = counts.nlargest(_MAX_BAR_CATEGORIES)

        fig = Figure(figsize=(7, 4), dpi=100)
        ax = fig.add_subplot(1, 1, 1)
        sns.barplot(x=[str(v) for v in counts.index], y=counts.to_numpy(), ax=ax)
        ax.set_title(f"Wykres słupkowy: liczba rekordów wg {column}")
        ax.set_xlabel(column)
        ax.set_ylabel("Liczba rekordów")
        _rotate_x_labels(ax)
        fig.tight_layout()
        return fig

    if value_column == column:
        raise ValueError(
            "Wykres słupkowy średniej wymaga dwóch różnych kolumn — "
            f"wybrano dwukrotnie '{column}'. Wybierz inną kolumnę dla osi X "
            "albo usuń value_column, aby pokazać liczebności."
        )
    _numeric_values(frame, value_column)
    _categorical_values(frame, column, max_unique=_MAX_GROUP_CATEGORIES)
    plot = frame[[column, value_column]].copy()
    plot[value_column] = pd.to_numeric(plot[value_column], errors="coerce")
    means = plot.groupby(column)[value_column].mean().dropna()
    if means.empty:
        raise ValueError(
            f"Brak kompletnych par wartości dla kolumn ('{column}', '{value_column}'). "
            "Wybierz inne kolumny albo uzupełnij braki przed rysowaniem wykresu."
        )

    fig = Figure(figsize=(7, 4), dpi=100)
    ax = fig.add_subplot(1, 1, 1)
    sns.barplot(x=[str(v) for v in means.index], y=means.to_numpy(), ax=ax)
    ax.set_title(f"Wykres słupkowy: średnia {value_column} wg {column}")
    ax.set_xlabel(column)
    ax.set_ylabel(f"Średnia: {value_column}")
    _rotate_x_labels(ax)
    fig.tight_layout()
    return fig


def correlation_matrix(source: SessionOrFrame) -> pd.DataFrame:
    frame = frame_of(source)
    usable: list[str] = []
    for column in numeric_columns(source):
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        if len(values) >= 2 and values.nunique() >= 2:
            usable.append(column)
    if len(usable) < 2:
        raise ValueError(
            "Analiza korelacji wymaga co najmniej dwóch kolumn numerycznych "
            "o co najmniej dwóch różnych wartościach. Wczytaj zbiór z takimi "
            "kolumnami albo usuń kolumny stałe."
        )
    numeric = pd.DataFrame(
        {c: pd.to_numeric(frame[c], errors="coerce") for c in usable}
    )
    return numeric.corr(method="pearson")


def strongest_correlations(
    source: SessionOrFrame, top_n: int = 5
) -> pd.DataFrame:
    if top_n <= 0:
        raise ValueError(f"Parametr top_n musi być dodatni, otrzymano: {top_n}.")
    matrix = correlation_matrix(source)
    rows: list[dict[str, object]] = []
    columns = list(matrix.columns)
    for i, col_x in enumerate(columns):
        for col_y in columns[i + 1 :]:
            r_value = float(matrix.loc[col_x, col_y])
            if pd.notna(r_value):
                rows.append(
                    {
                        "kolumna_x": col_x,
                        "kolumna_y": col_y,
                        "r": round(r_value, 3),
                        "abs_r": round(abs(r_value), 3),
                    }
                )
    result = pd.DataFrame(rows, columns=["kolumna_x", "kolumna_y", "r", "abs_r"])
    if result.empty:
        return result
    return result.sort_values("abs_r", ascending=False).head(top_n).reset_index(drop=True)


def _strength_label(abs_r: float) -> str:
    for threshold, label in _STRENGTH_LABELS:
        if abs_r >= threshold:
            return label
    return _STRENGTH_LABELS[-1][1]


def correlation_interpretation(source: SessionOrFrame, top_n: int = 3) -> str:
    strongest = strongest_correlations(source, top_n=top_n)
    lines = ["Analiza korelacji Pearsona (zależności liniowe między kolumnami numerycznymi):"]
    if strongest.empty:
        lines.append("Brak par kolumn, dla których można policzyć korelację.")
    for _, row in strongest.iterrows():
        r_value = float(row["r"])
        direction = "dodatnia" if r_value > 0 else "ujemna" if r_value < 0 else "brak"
        lines.append(
            f"- {row['kolumna_x']} × {row['kolumna_y']}: r = {r_value:.2f} "
            f"({_strength_label(abs(r_value))} korelacja {direction})."
            if direction != "brak"
            else f"- {row['kolumna_x']} × {row['kolumna_y']}: r = {r_value:.2f}."
        )
    lines.append(
        "Uwaga: korelacja nie oznacza przyczynowości i nie dowodzi, że jedna "
        "zmienna jest przyczyną drugiej; może wynikać ze wspólnej przyczyny, "
        "przypadku albo odwrotnej zależności. Ocena przyczyn wymaga dodatkowej "
        "analizy (np. wiedzy dziedzinowej i kontroli zmiennych zakłócających)."
    )
    lines.append(
        "Współczynnik Pearsona opisuje wyłącznie zależność liniową i jest "
        "wrażliwy na obserwacje odstające oraz braki danych — interpretuj "
        "go łącznie z wykresem punktowym i macierzą korelacji."
    )
    return "\n".join(lines)


def correlation_figure(source: SessionOrFrame) -> Figure:
    matrix = correlation_matrix(source)
    n = len(matrix.columns)
    fig = Figure(figsize=(max(6.0, 0.9 * n + 3.0), max(5.0, 0.7 * n + 2.0)), dpi=100)
    ax = fig.add_subplot(1, 1, 1)
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        cbar_kws={"label": "r Pearsona"},
        ax=ax,
    )
    ax.set_title("Macierz korelacji Pearsona")
    fig.tight_layout()
    return fig


def build_figure(
    source: SessionOrFrame,
    chart_type: str,
    *,
    column: str | None = None,
    x_column: str | None = None,
    y_column: str | None = None,
    value_column: str | None = None,
    by: str | None = None,
    bins: int | str = 30,
) -> Figure:
    if chart_type == "histogram":
        if column is None:
            raise ValueError("Wykres histogram wymaga podania column=...")
        return histogram_figure(source, column, bins=bins)
    if chart_type == "scatter":
        if x_column is None or y_column is None:
            raise ValueError(
                "Wykres punktowy wymaga podania x_column=... i y_column=..."
            )
        return scatter_figure(source, x_column, y_column)
    if chart_type == "box":
        if column is None:
            raise ValueError("Wykres pudełkowy wymaga podania column=...")
        return box_figure(source, column, by=by)
    if chart_type == "bar":
        if column is None:
            raise ValueError("Wykres słupkowy wymaga podania column=...")
        return bar_figure(source, column, value_column=value_column)
    if chart_type == "correlation":
        return correlation_figure(source)
    raise ValueError(
        f"Nieznany typ wykresu: '{chart_type}'. "
        "Dozwolone typy: histogram, scatter, box, bar, correlation."
    )


def save_figure(fig: Figure, path: Path | str) -> Path:
    target = Path(path)
    if target.suffix.lower() not in _SUPPORTED_SUFFIXES:
        raise ValueError(
            f"Nieobsługiwany format wykresu: '{target.suffix}'. "
            "Zapisz jako .png, .pdf albo .svg."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(target)
    except OSError as exc:
        raise OSError(
            f"Nie udało się zapisać wykresu do {target}: {exc}. "
            "Sprawdź, czy katalog docelowy istnieje i jest zapisywalny."
        ) from exc
    return target


def export_figure(
    fig: Figure,
    stem: Path | str,
    formats: tuple[str, ...] = ("png", "pdf"),
) -> list[Path]:
    base = Path(stem)
    if base.suffix:
        base = base.with_suffix("")
    saved: list[Path] = []
    for fmt in formats:
        suffix = fmt if fmt.startswith(".") else f".{fmt}"
        saved.append(save_figure(fig, base.with_suffix(suffix.lower())))
    return saved
