from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from session import DataSession
from cleaning import (
    drop_rows_with_missing,
    impute_missing,
    apply_range_rule,
    detect_outliers,
)

OUTPUT_DIR = Path("output")
CLEANED_CSV = OUTPUT_DIR / "cleaned.csv"
AUDIT_REPORT = OUTPUT_DIR / "audit_report.txt"

RANGE_RULES: dict[str, tuple[float | None, float | None]] = {
    "MedInc": (0.0, None),      
    "HouseAge": (0.0, 100.0),   
    "AveRooms": (1.0, None),    
    "Population": (0.0, None),
    "AveOccup": (0.0, None),
    "Latitude": (32.0, 42.0),   
    "Longitude": (-125.0, -114.0),
    "MedHouseVal": (0.0, None),
}

OUTLIER_COLUMNS = ["AveRooms", "MedHouseVal", "Population"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lab 6 — pipeline czyszczenia danych (Pandas, bez GUI)."
    )
    parser.add_argument("input_csv", help="Ścieżka do pliku CSV wejściowego")
    parser.add_argument(
        "--missing-strategy",
        choices=["drop_rows", "impute"],
        default="impute",
        help="Strategia obsługi braków: drop_rows (usuń wiersze) lub impute (imputacja mediana/moda). Domyślnie: impute.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(OUTPUT_DIR),
        help="Katalog wyjściowy (domyślnie: output).",
    )
    return parser.parse_args()


def print_profile(session: DataSession) -> None:
    prof = session.profile()
    print("\n=== PROFIL DANYCH (bieżący zbiór) ===")
    print(f"Rekordy: {len(session.current)}  Kolumny: {len(session.current.columns)}")
    print(f"Duplikaty pełne: {session.duplicate_count()}")
    print("\nProfil per kolumna:")
    print(prof.to_string())
    print("\nStatystyki opisowe (numeryczne):")
    print(session.summary_stats().to_string())


def run_pipeline(input_csv: str, missing_strategy: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    session = DataSession.from_csv(input_csv)
    initial_rows = len(session.current)
    print(f"\nWczytano: {input_csv}  ({initial_rows} rekordów, {len(session.current.columns)} kolumn)")

    print_profile(session)

    dup_entry = session.drop_exact_duplicates()
    print(f"\n[DUPILIKATY] Usunięto pełne duplikaty: {dup_entry.before - dup_entry.after}")

    cols_with_missing = [c for c in session.current.columns if session.current[c].isna().any()]
    print(f"\n[BRAKI] Kolumny z brakami: {cols_with_missing}")
    for col in cols_with_missing:
        missing_before = int(session.current[col].isna().sum())
        if missing_strategy == "drop_rows":
            entry = drop_rows_with_missing(session, col)
            print(f"  {col}: usunięto wierszy z brakami: {entry.before - entry.after}")
        else: 
            strat = "median" if pd.api.types.is_numeric_dtype(session.current[col]) else "mode"
            entry = impute_missing(session, col, strategy=strat)
            print(f"  {col}: imputacja ({strat}) uzupełniła {missing_before - entry.after} braków")

    print("\n[ZAKRES] Wykrycie wartości poza zdefiniowanym zakresem (tylko raport):")
    for col, (mn, mx) in RANGE_RULES.items():
        if col not in session.current.columns:
            continue
        entry = apply_range_rule(session, col, mn, mx)
        print(f"  {col}: zakres=[{mn}, {mx}], naruszeń: {entry.params['violations']}")

    print("\n[OUTLIERY] Wykrycie obserwacji odstających metodą IQR (tylko raport):")
    for col in OUTLIER_COLUMNS:
        if col not in session.current.columns:
            continue
        entry = detect_outliers(session, col)
        print(f"  {col}: outlierów IQR (f=1.5): {entry.params['outliers']}")

    cleaned_path = output_dir / "cleaned.csv"
    session.current.to_csv(cleaned_path, index=False)
    report_path = output_dir / "audit_report.txt"
    session.export_report(report_path)

    print(f"\n=== ZAPISZO ===")
    print(f"  Oczyszczony zbiór: {cleaned_path} ({len(session.current)} rekordów)")
    print(f"  Raport zmian:      {report_path}")
    print(f"  Rekordy przed/po:  {initial_rows} -> {len(session.current)}")


def main() -> None:
    args = parse_args()
    try:
        run_pipeline(args.input_csv, args.missing_strategy, Path(args.output_dir))
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"BŁĄD: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001
        print(f"BŁĄD (nieoczekiwany): {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
