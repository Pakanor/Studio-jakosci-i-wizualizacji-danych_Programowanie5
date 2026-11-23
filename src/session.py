from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class AuditEntry:

    timestamp: str
    operation: str
    params: dict[str, Any]
    before: int
    after: int


@dataclass
class DataSession:

    raw: pd.DataFrame
    current: pd.DataFrame = field(init=False)
    audit_log: list[AuditEntry] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.current = self.raw.copy(deep=True)

    @classmethod
    def from_csv(cls, path: Path | str) -> "DataSession":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Plik nie istnieje: {path}")
        if path.stat().st_size == 0:
            raise ValueError(f"Plik jest pusty: {path}")

        last_error: Exception | None = None
        for encoding in ("utf-8", "latin-1", "cp1250"):
            try:
                frame = pd.read_csv(path, sep=None, engine="python", encoding=encoding)
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                continue
        else:
            raise ValueError(f"Nie można wczytać pliku {path}: {last_error}")

        if frame.empty:
            raise ValueError(f"Plik nie zawiera rekordów: {path}")
        return cls(frame)

    def profile(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "dtype": self.current.dtypes.astype(str),
                "missing": self.current.isna().sum(),
                "missing_pct": self.current.isna().mean().mul(100).round(2),
                "unique": self.current.nunique(dropna=True),
            }
        )

    def summary_stats(self) -> pd.DataFrame:
        return self.current.describe(include="number")

    def duplicate_count(self) -> int:
        return int(self.current.duplicated().sum())

    def missing_counts(self) -> pd.Series:
        return self.current.isna().sum()

    def iqr_mask(self, column: str, factor: float = 1.5) -> pd.Series:
        
        if column not in self.current.columns:
            raise KeyError(f"Kolumna nie istnieje: {column}")
        values = pd.to_numeric(self.current[column], errors="coerce")
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            return pd.Series(False, index=self.current.index)
        return (values < q1 - factor * iqr) | (values > q3 + factor * iqr)

    def range_violation_mask(
        self, column: str, min_val: float | None, max_val: float | None
    ) -> pd.Series:
        if column not in self.current.columns:
            raise KeyError(f"Kolumna nie istnieje: {column}")
        values = pd.to_numeric(self.current[column], errors="coerce")
        mask = pd.Series(False, index=self.current.index)
        if min_val is not None:
            mask = mask | (values < min_val)
        if max_val is not None:
            mask = mask | (values > max_val)
        return mask

    def _record(self, operation: str, params: dict[str, Any], before: int, after: int) -> AuditEntry:
        entry = AuditEntry(
            timestamp=datetime.now(timezone.utc).isoformat(),
            operation=operation,
            params=params,
            before=before,
            after=after,
        )
        self.audit_log.append(entry)
        return entry

    def drop_exact_duplicates(self) -> AuditEntry:
        before = len(self.current)
        self.current = self.current.drop_duplicates().copy(deep=True)
        after = len(self.current)
        return self._record("drop_exact_duplicates", {}, before, after)

    def drop_duplicates_by_key(self, key: str) -> AuditEntry:
        if key not in self.current.columns:
            raise KeyError(f"Kolumna klucza nie istnieje: {key}")
        before = len(self.current)
        self.current = self.current.drop_duplicates(subset=[key]).copy(deep=True)
        after = len(self.current)
        return self._record("drop_duplicates_by_key", {"key": key}, before, after)

    def reset(self) -> AuditEntry:
        before = len(self.current)
        self.current = self.raw.copy(deep=True)
        after = len(self.current)
        return self._record("reset", {}, before, after)

    def export_report(self, path: Path | str) -> None:
        path = Path(path)
        lines: list[str] = []
        lines.append("RAPORT ZMIAN (AUDIT LOG)")
        lines.append("=" * 40)
        lines.append("")
        for entry in self.audit_log:
            lines.append(f"Czas:        {entry.timestamp}")
            lines.append(f"Operacja:    {entry.operation}")
            lines.append(f"Parametry:   {entry.params}")
            lines.append(f"Rekordy przed: {entry.before}")
            lines.append(f"Rekordy po:    {entry.after}")
            lines.append("-" * 40)
        lines.append("")
        lines.append(f"Łączna liczba operacji: {len(self.audit_log)}")
        path.write_text("\n".join(lines), encoding="utf-8")
