from __future__ import annotations

from typing import Literal

import pandas as pd

from session import DataSession, AuditEntry


def drop_rows_with_missing(session: DataSession, column: str) -> AuditEntry:
    
    if column not in session.current.columns:
        raise KeyError(f"Kolumna nie istnieje: {column}")
    before = len(session.current)
    session.current = session.current.dropna(subset=[column]).copy(deep=True)
    after = len(session.current)
    return session._record("drop_rows_with_missing", {"column": column}, before, after)


def impute_missing(
    session: DataSession,
    column: str,
    strategy: Literal["median", "mode", "constant"] = "median",
    constant_value: object = None,
) -> AuditEntry:
   
    if column not in session.current.columns:
        raise KeyError(f"Kolumna nie istnieje: {column}")
    before_missing = int(session.current[column].isna().sum())
    if before_missing == 0:
        return session._record(
            "impute_missing", {"column": column, "strategy": strategy}, len(session.current), len(session.current)
        )

    if strategy == "median":
        values = pd.to_numeric(session.current[column], errors="coerce")
        fill = values.median()
        if pd.isna(fill):
            raise ValueError(f"Nie można obliczyć mediany dla kolumny {column} (brak danych liczbowych)")
    elif strategy == "mode":
        mode_vals = session.current[column].mode(dropna=True)
        if mode_vals.empty:
            raise ValueError(f"Nie można obliczyć dominanty dla kolumny {column}")
        fill = mode_vals.iloc[0]
    elif strategy == "constant":
        if constant_value is None:
            raise ValueError("Dla strategii 'constant' trzeba podać constant_value")
        fill = constant_value
    else:
        raise ValueError(f"Nieznana strategia imputacji: {strategy}")

    session.current[column] = session.current[column].fillna(fill)
    after_missing = int(session.current[column].isna().sum())
    return session._record(
        "impute_missing",
        {"column": column, "strategy": strategy, "fill_value": str(fill)},
        before_missing,
        after_missing,
    )


def apply_range_rule(
    session: DataSession, column: str, min_val: float | None, max_val: float | None
) -> AuditEntry:
    
    if column not in session.current.columns:
        raise KeyError(f"Kolumna nie istnieje: {column}")
    mask = session.range_violation_mask(column, min_val, max_val)
    count = int(mask.sum())
    return session._record(
        "apply_range_rule",
        {"column": column, "min": min_val, "max": max_val, "violations": count},
        len(session.current),
        len(session.current),
    )


def detect_outliers(session: DataSession, column: str, factor: float = 1.5) -> AuditEntry:
    if column not in session.current.columns:
        raise KeyError(f"Kolumna nie istnieje: {column}")
    mask = session.iqr_mask(column, factor=factor)
    count = int(mask.sum())
    return session._record(
        "detect_outliers",
        {"column": column, "method": "iqr", "factor": factor, "outliers": count},
        len(session.current),
        len(session.current),
    )
