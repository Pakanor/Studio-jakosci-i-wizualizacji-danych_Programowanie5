from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from session import DataSession
from cleaning import (
    apply_range_rule,
    detect_outliers,
    impute_missing,
)
from clean_data import OUTLIER_COLUMNS, RANGE_RULES
from visualization import (
    bar_figure,
    box_figure,
    correlation_figure,
    correlation_interpretation,
    correlation_matrix,
    export_figure,
    histogram_figure,
    numeric_columns,
    scatter_figure,
    strongest_correlations,
    categorical_columns,
)

DEFAULT_INPUT = "data/california_housing_modified.csv"
OUTPUT_DIR = Path("output/charts")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generowanie wykresów przed/po czyszczeniu danych + analiza "
        "korelacji. Każdy wykres zapisywany jako PNG i PDF."
    )
    parser.add_argument(
        "input_csv",
        nargs="?",
        default=DEFAULT_INPUT,
        help=f"Ścieżka do pliku CSV wejściowego (domyślnie: {DEFAULT_INPUT}).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(OUTPUT_DIR),
        help="Katalog wyjściowy (domyślnie: output/charts).",
    )
    return parser.parse_args()


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def _bar_source(session: DataSession) -> tuple[DataSession, str, str | None] | None:
    categories = categorical_columns(session)
    if categories:
        return session, categories[0], None
    frame = session.current
    numeric = numeric_columns(session)
    if "HouseAge" in numeric and "MedHouseVal" in numeric:
        derived = DataSession(frame.copy(deep=True))
        derived.current["HouseAge_bin"] = pd.cut(
            pd.to_numeric(derived.current["HouseAge"], errors="coerce"),
            bins=[-float("inf"), 20, 40, 60, float("inf")],
            labels=["0-20", "21-40", "41-60", "60+"],
        )
        return derived, "HouseAge_bin", "MedHouseVal"
    for column in numeric:
        if frame[column].nunique(dropna=True) <= 30:
            return session, column, None
    return None


def _chart_specs(
    session: DataSession,
) -> list[tuple[str, Figure]]:
    numeric = numeric_columns(session)
    specs: list[tuple[str, Figure]] = []
    if not numeric:
        return specs

    target = "MedHouseVal" if "MedHouseVal" in numeric else numeric[0]
    specs.append((f"histogram_{_safe(target)}", histogram_figure(session, target)))

    if "MedInc" in numeric and "MedHouseVal" in numeric:
        x_col, y_col = "MedInc", "MedHouseVal"
    elif len(numeric) >= 2:
        x_col, y_col = numeric[0], numeric[1]
    else:
        x_col = y_col = None
    if x_col is not None and y_col is not None:
        specs.append(
            (
                f"scatter_{_safe(x_col)}_vs_{_safe(y_col)}",
                scatter_figure(session, x_col, y_col),
            )
        )

    specs.append((f"box_{_safe(target)}", box_figure(session, target)))

    bar = _bar_source(session)
    if bar is not None:
        bar_session, bar_column, bar_value = bar
        specs.append(
            (
                f"bar_{_safe(bar_column)}",
                bar_figure(bar_session, bar_column, value_column=bar_value),
            )
        )

    specs.append(("correlation_heatmap", correlation_figure(session)))
    return specs


def generate_set(session: DataSession, out_dir: Path, label: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    print(f"\n--- Wykresy {label} ({out_dir}) ---")
    for stem, fig in _chart_specs(session):
        try:
            paths = export_figure(fig, out_dir / stem, formats=("png", "pdf"))
        except (ValueError, OSError) as exc:
            print(f"  POMINIĘTO {stem}: {exc}")
            continue
        saved.extend(paths)
        print(f"  zapisano: {', '.join(str(p) for p in paths)}")
    return saved


def clean_session(session: DataSession) -> None:
    dup = session.drop_exact_duplicates()
    print(f"\n[CZYSZCZENIE] Usunięto pełne duplikaty: {dup.before - dup.after}")

    for column in [c for c in session.current.columns if session.current[c].isna().any()]:
        strategy = (
            "median"
            if pd.api.types.is_numeric_dtype(session.current[column])
            else "mode"
        )
        entry = impute_missing(session, column, strategy=strategy)
        print(f"  {column}: imputacja ({strategy}) braków przed/po: {entry.before} -> {entry.after}")

    for column, (min_val, max_val) in RANGE_RULES.items():
        if column in session.current.columns:
            entry = apply_range_rule(session, column, min_val, max_val)
            print(f"  [zakres] {column} [{min_val}, {max_val}]: naruszeń {entry.params['violations']}")

    for column in OUTLIER_COLUMNS:
        if column in session.current.columns:
            entry = detect_outliers(session, column)
            print(f"  [outliery IQR] {column}: {entry.params['outliers']}")


def write_correlation_report(
    path: Path,
    input_csv: str,
    before: DataSession,
    after: DataSession,
) -> None:
    lines: list[str] = []
    lines.append("RAPORT KORELACJI (PRZED / PO CZYSZCZENIU)")
    lines.append("=" * 60)
    lines.append(f"Plik wejściowy: {input_csv}")
    lines.append(f"Rekordy przed/po czyszczeniu: {len(before.current)} -> {len(after.current)}")
    lines.append("")
    for label, session in (("PRZED czyszczeniem (dane surowe)", before), ("PO czyszczeniu", after)):
        lines.append(f"--- {label} ---")
        try:
            lines.append(correlation_interpretation(session))
            lines.append("")
            lines.append("Najsilniejsze pary (|r| malejąco):")
            lines.append(strongest_correlations(session, top_n=5).to_string(index=False))
            lines.append("")
            lines.append("Macierz korelacji Pearsona:")
            lines.append(correlation_matrix(session).round(2).to_string())
        except ValueError as exc:
            lines.append(f"Korelacji nie policzono: {exc}")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run(input_csv: str, output_dir: Path) -> None:
    sns.set_theme(style="whitegrid")

    session = DataSession.from_csv(input_csv)
    print(f"Wczytano: {input_csv} ({len(session.current)} rekordów, "
          f"{len(session.current.columns)} kolumn)")

    before = DataSession(session.raw.copy(deep=True))
    generate_set(before, output_dir / "before", "PRZED czyszczeniem")

    clean_session(session)
    generate_set(session, output_dir / "after", "PO czyszczeniu")

    report_path = output_dir / "correlation_report.txt"
    write_correlation_report(report_path, input_csv, before, session)
    print(f"\nRaport korelacji: {report_path}")
    print(correlation_interpretation(session))


def main() -> None:
    args = parse_args()
    try:
        run(args.input_csv, Path(args.output_dir))
    except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
        print(f"BŁĄD: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
