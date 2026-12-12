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


def _validate_factor(factor: float) -> None:
    if factor <= 0:
        raise ValueError(f"Współczynnik IQR musi być dodatni, otrzymano: {factor}.")


def _numeric_values_or_raise(session: DataSession, column: str) -> pd.Series:
    if column not in session.current.columns:
        raise KeyError(f"Kolumna nie istnieje: {column}")
    values = pd.to_numeric(session.current[column], errors="coerce")
    if int(values.notna().sum()) == 0:
        raise ValueError(
            f"Kolumna '{column}' nie zawiera danych liczbowych. Wybierz kolumnę numeryczną."
        )
    return values


def drop_range_violations(
    session: DataSession, column: str, min_val: float | None, max_val: float | None
) -> AuditEntry:
    if column not in session.current.columns:
        raise KeyError(f"Kolumna nie istnieje: {column}")
    if min_val is None and max_val is None:
        raise ValueError("Podaj co najmniej jedną granicę zakresu (min lub max).")
    if min_val is not None and max_val is not None and min_val > max_val:
        raise ValueError(f"Granica min ({min_val}) nie może być większa od max ({max_val}).")
    _numeric_values_or_raise(session, column)
    mask = session.range_violation_mask(column, min_val, max_val)
    count = int(mask.sum())
    before = len(session.current)
    session.current = session.current.loc[~mask].copy(deep=True)
    return session._record(
        "drop_range_violations",
        {"column": column, "min": min_val, "max": max_val, "violations": count},
        before,
        len(session.current),
    )


def drop_outliers(session: DataSession, column: str, factor: float = 1.5) -> AuditEntry:
    _validate_factor(factor)
    _numeric_values_or_raise(session, column)
    mask = session.iqr_mask(column, factor=factor)
    count = int(mask.sum())
    before = len(session.current)
    session.current = session.current.loc[~mask].copy(deep=True)
    return session._record(
        "drop_outliers",
        {"column": column, "method": "iqr", "factor": factor, "outliers": count},
        before,
        len(session.current),
    )


def clip_outliers(session: DataSession, column: str, factor: float = 1.5) -> AuditEntry:
    _validate_factor(factor)
    values = _numeric_values_or_raise(session, column)
    count = int(session.iqr_mask(column, factor=factor).sum())
    q1, q3 = values.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower: float | None = None
    upper: float | None = None
    if not pd.isna(iqr) and iqr != 0:
        lower = float(q1 - factor * iqr)
        upper = float(q3 + factor * iqr)
        session.current[column] = values.clip(lower=lower, upper=upper)
    return session._record(
        "clip_outliers",
        {
            "column": column,
            "method": "iqr",
            "factor": factor,
            "outliers": count,
            "lower": lower,
            "upper": upper,
        },
        len(session.current),
        len(session.current),
    )


def mark_outliers(session: DataSession, column: str, factor: float = 1.5) -> AuditEntry:
    _validate_factor(factor)
    _numeric_values_or_raise(session, column)
    mask = session.iqr_mask(column, factor=factor)
    count = int(mask.sum())
    marker_column = f"{column}_outlier"
    session.current[marker_column] = mask.to_numpy(dtype=bool)
    return session._record(
        "mark_outliers",
        {
            "column": column,
            "method": "iqr",
            "factor": factor,
            "outliers": count,
            "marker_column": marker_column,
        },
        len(session.current),
        len(session.current),
    )
