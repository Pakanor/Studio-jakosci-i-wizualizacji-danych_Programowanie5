from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

try:
    from .session import AuditEntry, DataSession
    from .cleaning import (
        clip_outliers,
        detect_outliers,
        drop_outliers,
        drop_range_violations,
        drop_rows_with_missing,
        apply_range_rule,
        impute_missing,
        mark_outliers,
    )
    from .visualization import build_figure, categorical_columns, numeric_columns, save_figure
except ImportError:
    from session import AuditEntry, DataSession
    from cleaning import (
        clip_outliers,
        detect_outliers,
        drop_outliers,
        drop_range_violations,
        drop_rows_with_missing,
        apply_range_rule,
        impute_missing,
        mark_outliers,
    )
    from visualization import build_figure, categorical_columns, numeric_columns, save_figure

PREVIEW_LIMIT = 100
CHART_TYPES: dict[str, str] = {
    "Histogram": "histogram",
    "Wykres punktowy": "scatter",
    "Wykres pudełkowy": "box",
    "Wykres słupkowy": "bar",
    "Korelacja (heatmapa)": "correlation",
}
NO_VALUE_LABEL = "(brak — liczebności)"
NO_GROUP_LABEL = "(brak)"


def _format_value(value: object) -> str:
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def preview_data(
    session: DataSession | None, limit: int = PREVIEW_LIMIT
) -> tuple[list[str], list[list[str]]]:
    if session is None:
        return [], []
    frame = session.current
    rows = [
        [_format_value(value) for value in row]
        for row in frame.head(limit).itertuples(index=False, name=None)
    ]
    return list(frame.columns), rows


def profile_data(session: DataSession | None) -> list[list[str]]:
    if session is None:
        return []
    profile = session.profile()
    return [
        [
            str(index),
            str(row["dtype"]),
            str(int(row["missing"])),
            _format_value(row["missing_pct"]),
            str(int(row["unique"])),
        ]
        for index, row in profile.iterrows()
    ]


def stats_data(session: DataSession | None) -> tuple[list[str], list[list[str]]]:
    if session is None:
        return [], []
    stats = session.summary_stats()
    if stats.empty:
        return [], []
    rows = [
        [str(index)] + [_format_value(value) for value in stats.loc[index]]
        for index in stats.index
    ]
    return list(stats.columns), rows


def audit_data(session: DataSession | None) -> list[list[str]]:
    if session is None:
        return []
    return [
        [entry.timestamp, entry.operation, str(entry.params), f"{entry.before} -> {entry.after}"]
        for entry in session.audit_log
    ]


class DataStudioApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.session: DataSession | None = None
        self._operation_widgets: list[ttk.Widget] = []
        self.var_status = tk.StringVar(value="Nie wczytano danych.")
        self.var_file = tk.StringVar(value="Nie wczytano pliku.")
        self.var_preview_info = tk.StringVar(value="")
        self.var_records = tk.StringVar(value="—")
        self.var_columns_count = tk.StringVar(value="—")
        self.var_duplicates = tk.StringVar(value="—")
        self.var_missing_column = tk.StringVar()
        self.var_strategy = tk.StringVar(value="median")
        self.var_constant = tk.StringVar()
        self.var_dup_key = tk.StringVar()
        self.var_range_column = tk.StringVar()
        self.var_range_min = tk.StringVar()
        self.var_range_max = tk.StringVar()
        self.var_outlier_column = tk.StringVar()
        self.var_iqr_factor = tk.StringVar(value="1.5")
        self.var_chart_type = tk.StringVar(value="Histogram")
        self.var_chart_column = tk.StringVar()
        self.var_chart_x = tk.StringVar()
        self.var_chart_y = tk.StringVar()
        self.var_chart_value = tk.StringVar(value=NO_VALUE_LABEL)
        self.var_chart_by = tk.StringVar(value=NO_GROUP_LABEL)
        self.var_chart_bins = tk.StringVar(value="30")
        self.var_chart_info = tk.StringVar(
            value="Brak wykresu — wczytaj dane, wybierz typ i kolumny, a następnie Pokaż wykres."
        )
        self.current_figure: Figure | None = None
        self.chart_canvas: FigureCanvasTkAgg | None = None
        self.root.title("Studio jakości i wizualizacji danych")
        self.root.geometry("1150x720")
        self.root.minsize(900, 560)
        self._build_widgets()
        self._refresh_all()

    def _build_widgets(self) -> None:
        status = ttk.Label(
            self.root, textvariable=self.var_status, relief=tk.SUNKEN, anchor=tk.W
        )
        status.pack(side=tk.BOTTOM, fill=tk.X)

        header = ttk.Frame(self.root, padding=8)
        header.pack(side=tk.TOP, fill=tk.X)
        ttk.Button(header, text="Wczytaj plik CSV...", command=self.on_load_clicked).pack(
            side=tk.LEFT
        )
        self.btn_reset = ttk.Button(
            header, text="Przywróć dane surowe", command=self.on_reset_clicked, state=tk.DISABLED
        )
        self.btn_reset.pack(side=tk.LEFT, padx=(8, 0))
        self.btn_export_csv = ttk.Button(
            header, text="Eksportuj CSV", command=self.on_export_csv_clicked, state=tk.DISABLED
        )
        self.btn_export_csv.pack(side=tk.LEFT, padx=(8, 0))
        self.btn_export_report = ttk.Button(
            header,
            text="Eksportuj raport zmian",
            command=self.on_export_report_clicked,
            state=tk.DISABLED,
        )
        self.btn_export_report.pack(side=tk.LEFT, padx=(8, 0))
        ttk.Label(header, textvariable=self.var_file).pack(side=tk.LEFT, padx=(16, 0))

        notebook = ttk.Notebook(self.root)
        notebook.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        tab_data = ttk.Frame(notebook)
        notebook.add(tab_data, text="Dane")
        ttk.Label(tab_data, textvariable=self.var_preview_info).pack(
            side=tk.TOP, fill=tk.X, pady=(6, 0), padx=8
        )
        self.preview_tree = self._make_tree(tab_data, ())

        tab_profile = ttk.Frame(notebook)
        notebook.add(tab_profile, text="Profil")
        summary = ttk.Frame(tab_profile, padding=8)
        summary.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(summary, text="Rekordy:").grid(row=0, column=0, sticky=tk.W)
        ttk.Label(summary, textvariable=self.var_records).grid(row=0, column=1, sticky=tk.W, padx=(4, 16))
        ttk.Label(summary, text="Kolumny:").grid(row=0, column=2, sticky=tk.W)
        ttk.Label(summary, textvariable=self.var_columns_count).grid(row=0, column=3, sticky=tk.W, padx=(4, 16))
        ttk.Label(summary, text="Pełne duplikaty:").grid(row=0, column=4, sticky=tk.W)
        ttk.Label(summary, textvariable=self.var_duplicates).grid(row=0, column=5, sticky=tk.W, padx=(4, 0))
        ttk.Label(tab_profile, text="Profil kolumn:").pack(side=tk.TOP, fill=tk.X, padx=8)
        self.profile_tree = self._make_tree(
            tab_profile, ("Kolumna", "Typ", "Braki", "Braki (%)", "Unikalne wartości")
        )
        ttk.Label(tab_profile, text="Statystyki opisowe (kolumny numeryczne):").pack(
            side=tk.TOP, fill=tk.X, padx=8, pady=(8, 0)
        )
        self.stats_tree = self._make_tree(tab_profile, ())

        tab_clean = ttk.Frame(notebook)
        notebook.add(tab_clean, text="Czyszczenie")
        self._build_cleaning_tab(tab_clean)

        tab_chart = ttk.Frame(notebook)
        notebook.add(tab_chart, text="Wizualizacja")
        self._build_chart_tab(tab_chart)

        tab_audit = ttk.Frame(notebook)
        notebook.add(tab_audit, text="Dziennik zmian")
        ttk.Label(
            tab_audit,
            text="Operacje wykonane w bieżącej sesji (audit log):",
        ).pack(side=tk.TOP, fill=tk.X, padx=8, pady=(6, 0))
        self.audit_tree = self._make_tree(
            tab_audit, ("Czas", "Operacja", "Parametry", "Rekordy (przed -> po)")
        )

    def _make_tree(self, parent: ttk.Widget, columns: tuple[str, ...]) -> ttk.Treeview:
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.BOTH, expand=True)
        tree = ttk.Treeview(frame, columns=columns, show="headings")
        yscroll = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=tree.yview)
        xscroll = ttk.Scrollbar(frame, orient=tk.HORIZONTAL, command=tree.xview)
        tree.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        tree.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        for column in columns:
            tree.heading(column, text=column)
            tree.column(column, width=140, anchor=tk.W)
        return tree

    def _build_cleaning_tab(self, parent: ttk.Widget) -> None:
        missing_frame = ttk.LabelFrame(parent, text="Braki danych", padding=8)
        missing_frame.pack(fill=tk.X, padx=8, pady=(8, 4))
        ttk.Label(missing_frame, text="Kolumna:").grid(row=0, column=0, sticky=tk.W)
        self.combo_missing_column = ttk.Combobox(
            missing_frame, textvariable=self.var_missing_column, state="readonly", width=24
        )
        self.combo_missing_column.grid(row=0, column=1, padx=(4, 12), sticky=tk.W)
        ttk.Label(missing_frame, text="Strategia:").grid(row=0, column=2, sticky=tk.W)
        self.combo_strategy = ttk.Combobox(
            missing_frame,
            textvariable=self.var_strategy,
            values=["median", "mode", "constant"],
            state="readonly",
            width=12,
        )
        self.combo_strategy.grid(row=0, column=3, padx=(4, 12), sticky=tk.W)
        self.combo_strategy.bind(
            "<<ComboboxSelected>>", lambda _event: self._sync_constant_entry()
        )
        ttk.Label(missing_frame, text="Stała:").grid(row=0, column=4, sticky=tk.W)
        self.entry_constant = ttk.Entry(missing_frame, textvariable=self.var_constant, width=16)
        self.entry_constant.grid(row=0, column=5, padx=(4, 12), sticky=tk.W)
        self.btn_drop_missing = ttk.Button(
            missing_frame,
            text="Usuń wiersze z brakami",
            command=self.on_drop_missing_rows,
        )
        self.btn_drop_missing.grid(row=0, column=6, padx=(0, 8), sticky=tk.W)
        self.btn_impute = ttk.Button(
            missing_frame, text="Uzupełnij braki", command=self.on_impute_missing
        )
        self.btn_impute.grid(row=0, column=7, sticky=tk.W)

        duplicates_frame = ttk.LabelFrame(parent, text="Duplikaty", padding=8)
        duplicates_frame.pack(fill=tk.X, padx=8, pady=4)
        self.btn_drop_duplicates = ttk.Button(
            duplicates_frame,
            text="Usuń pełne duplikaty",
            command=self.on_drop_exact_duplicates,
        )
        self.btn_drop_duplicates.grid(row=0, column=0, sticky=tk.W)
        ttk.Label(duplicates_frame, text="Klucz:").grid(row=0, column=1, padx=(16, 0), sticky=tk.W)
        self.combo_dup_key = ttk.Combobox(
            duplicates_frame, textvariable=self.var_dup_key, state="readonly", width=24
        )
        self.combo_dup_key.grid(row=0, column=2, padx=(4, 8), sticky=tk.W)
        self.btn_drop_duplicates_key = ttk.Button(
            duplicates_frame,
            text="Usuń duplikaty po kluczu",
            command=self.on_drop_duplicates_by_key,
        )
        self.btn_drop_duplicates_key.grid(row=0, column=3, sticky=tk.W)

        range_frame = ttk.LabelFrame(parent, text="Reguła zakresu (tylko raport lub usunięcie)", padding=8)
        range_frame.pack(fill=tk.X, padx=8, pady=4)
        ttk.Label(range_frame, text="Kolumna:").grid(row=0, column=0, sticky=tk.W)
        self.combo_range_column = ttk.Combobox(
            range_frame, textvariable=self.var_range_column, state="readonly", width=24
        )
        self.combo_range_column.grid(row=0, column=1, padx=(4, 12), sticky=tk.W)
        ttk.Label(range_frame, text="Min:").grid(row=0, column=2, sticky=tk.W)
        self.entry_range_min = ttk.Entry(range_frame, textvariable=self.var_range_min, width=14)
        self.entry_range_min.grid(row=0, column=3, padx=(4, 12), sticky=tk.W)
        ttk.Label(range_frame, text="Max:").grid(row=0, column=4, sticky=tk.W)
        self.entry_range_max = ttk.Entry(range_frame, textvariable=self.var_range_max, width=14)
        self.entry_range_max.grid(row=0, column=5, padx=(4, 12), sticky=tk.W)
        self.btn_range_check = ttk.Button(
            range_frame, text="Sprawdź zakres", command=self.on_check_range
        )
        self.btn_range_check.grid(row=0, column=6, padx=(0, 8), sticky=tk.W)
        self.btn_range_drop = ttk.Button(
            range_frame,
            text="Usuń rekordy poza zakresem",
            command=self.on_drop_range_violations,
        )
        self.btn_range_drop.grid(row=0, column=7, sticky=tk.W)

        outlier_frame = ttk.LabelFrame(parent, text="Obserwacje odstające (IQR)", padding=8)
        outlier_frame.pack(fill=tk.X, padx=8, pady=4)
        ttk.Label(outlier_frame, text="Kolumna:").grid(row=0, column=0, sticky=tk.W)
        self.combo_outlier_column = ttk.Combobox(
            outlier_frame, textvariable=self.var_outlier_column, state="readonly", width=24
        )
        self.combo_outlier_column.grid(row=0, column=1, padx=(4, 12), sticky=tk.W)
        ttk.Label(outlier_frame, text="Współczynnik:").grid(row=0, column=2, sticky=tk.W)
        self.entry_iqr_factor = ttk.Entry(
            outlier_frame, textvariable=self.var_iqr_factor, width=10
        )
        self.entry_iqr_factor.grid(row=0, column=3, padx=(4, 12), sticky=tk.W)
        self.btn_outlier_detect = ttk.Button(
            outlier_frame, text="Wykryj", command=self.on_detect_outliers
        )
        self.btn_outlier_detect.grid(row=0, column=4, padx=(0, 8), sticky=tk.W)
        self.btn_outlier_mark = ttk.Button(
            outlier_frame, text="Oznacz", command=self.on_mark_outliers
        )
        self.btn_outlier_mark.grid(row=0, column=5, padx=(0, 8), sticky=tk.W)
        self.btn_outlier_clip = ttk.Button(
            outlier_frame, text="Przytnij", command=self.on_clip_outliers
        )
        self.btn_outlier_clip.grid(row=0, column=6, padx=(0, 8), sticky=tk.W)
        self.btn_outlier_drop = ttk.Button(
            outlier_frame, text="Usuń outliery", command=self.on_drop_outliers
        )
        self.btn_outlier_drop.grid(row=0, column=7, sticky=tk.W)

        self._operation_widgets = [
            self.combo_missing_column,
            self.combo_strategy,
            self.entry_constant,
            self.btn_drop_missing,
            self.btn_impute,
            self.btn_drop_duplicates,
            self.combo_dup_key,
            self.btn_drop_duplicates_key,
            self.combo_range_column,
            self.entry_range_min,
            self.entry_range_max,
            self.btn_range_check,
            self.btn_range_drop,
            self.combo_outlier_column,
            self.entry_iqr_factor,
            self.btn_outlier_detect,
            self.btn_outlier_mark,
            self.btn_outlier_clip,
            self.btn_outlier_drop,
        ]

    def _build_chart_tab(self, parent: ttk.Widget) -> None:
        controls = ttk.LabelFrame(parent, text="Wykres", padding=8)
        controls.pack(fill=tk.X, padx=8, pady=(8, 4))
        ttk.Label(controls, text="Typ wykresu:").grid(row=0, column=0, sticky=tk.W)
        self.combo_chart_type = ttk.Combobox(
            controls,
            textvariable=self.var_chart_type,
            values=list(CHART_TYPES),
            state="readonly",
            width=20,
        )
        self.combo_chart_type.grid(row=0, column=1, padx=(4, 12), sticky=tk.W)
        self.combo_chart_type.bind(
            "<<ComboboxSelected>>", lambda _event: self._refresh_chart_controls()
        )
        self.btn_show_chart = ttk.Button(
            controls, text="Pokaż wykres", command=self.on_show_chart
        )
        self.btn_show_chart.grid(row=0, column=2, padx=(0, 8), sticky=tk.W)
        self.btn_export_chart_png = ttk.Button(
            controls,
            text="Zapisz PNG",
            command=lambda: self.on_export_chart_clicked("png"),
        )
        self.btn_export_chart_png.grid(row=0, column=3, padx=(0, 8), sticky=tk.W)
        self.btn_export_chart_pdf = ttk.Button(
            controls,
            text="Zapisz PDF",
            command=lambda: self.on_export_chart_clicked("pdf"),
        )
        self.btn_export_chart_pdf.grid(row=0, column=4, sticky=tk.W)

        ttk.Label(controls, text="Kolumna:").grid(row=1, column=0, pady=(8, 0), sticky=tk.W)
        self.combo_chart_column = ttk.Combobox(
            controls, textvariable=self.var_chart_column, state="readonly", width=24
        )
        self.combo_chart_column.grid(row=1, column=1, padx=(4, 12), pady=(8, 0), sticky=tk.W)
        ttk.Label(controls, text="Kolumna X:").grid(row=1, column=2, pady=(8, 0), sticky=tk.W)
        self.combo_chart_x = ttk.Combobox(
            controls, textvariable=self.var_chart_x, state="readonly", width=24
        )
        self.combo_chart_x.grid(row=1, column=3, padx=(4, 12), pady=(8, 0), sticky=tk.W)
        ttk.Label(controls, text="Kolumna Y:").grid(row=1, column=4, pady=(8, 0), sticky=tk.W)
        self.combo_chart_y = ttk.Combobox(
            controls, textvariable=self.var_chart_y, state="readonly", width=24
        )
        self.combo_chart_y.grid(row=1, column=5, padx=(4, 0), pady=(8, 0), sticky=tk.W)

        ttk.Label(controls, text="Wartość (słupkowy):").grid(row=2, column=0, pady=(8, 0), sticky=tk.W)
        self.combo_chart_value = ttk.Combobox(
            controls, textvariable=self.var_chart_value, state="readonly", width=24
        )
        self.combo_chart_value.grid(row=2, column=1, padx=(4, 12), pady=(8, 0), sticky=tk.W)
        ttk.Label(controls, text="Grupowanie (pudełkowy):").grid(row=2, column=2, pady=(8, 0), sticky=tk.W)
        self.combo_chart_by = ttk.Combobox(
            controls, textvariable=self.var_chart_by, state="readonly", width=24
        )
        self.combo_chart_by.grid(row=2, column=3, padx=(4, 12), pady=(8, 0), sticky=tk.W)
        ttk.Label(controls, text="Przedziały (histogram):").grid(row=2, column=4, pady=(8, 0), sticky=tk.W)
        self.entry_chart_bins = ttk.Entry(controls, textvariable=self.var_chart_bins, width=10)
        self.entry_chart_bins.grid(row=2, column=5, padx=(4, 0), pady=(8, 0), sticky=tk.W)

        ttk.Label(parent, textvariable=self.var_chart_info).pack(
            side=tk.TOP, fill=tk.X, padx=8, pady=(4, 0)
        )
        self.chart_frame = ttk.Frame(parent)
        self.chart_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=8)

    def _refresh_all(self) -> None:
        self._refresh_preview()
        self._refresh_profile()
        self._refresh_cleaning_controls()
        self._refresh_chart_controls()
        self._fill_tree(self.audit_tree, audit_data(self.session))
        loaded = self.session is not None
        self.btn_reset.configure(state=tk.NORMAL if loaded else tk.DISABLED)
        self.btn_export_csv.configure(state=tk.NORMAL if loaded else tk.DISABLED)
        self.btn_export_report.configure(state=tk.NORMAL if loaded else tk.DISABLED)
        for widget in self._operation_widgets:
            if isinstance(widget, ttk.Combobox):
                widget.configure(state="readonly" if loaded else "disabled")
            else:
                widget.configure(state=tk.NORMAL if loaded else tk.DISABLED)
        self._sync_constant_entry()

    def _set_tree_columns(self, tree: ttk.Treeview, columns: list[str]) -> None:
        tree.configure(columns=columns)
        for column in columns:
            tree.heading(column, text=column)
            tree.column(column, width=140, anchor=tk.W)

    def _refresh_preview(self) -> None:
        columns, rows = preview_data(self.session)
        self._set_tree_columns(self.preview_tree, columns)
        self._fill_tree(self.preview_tree, rows)
        if self.session is None:
            self.var_preview_info.set("Brak danych — wczytaj plik CSV.")
        else:
            total = len(self.session.current)
            self.var_preview_info.set(
                f"Podgląd pierwszych {len(rows)} z {total} rekordów (bieżący zbiór)."
            )

    def _refresh_profile(self) -> None:
        if self.session is None:
            self.var_records.set("—")
            self.var_columns_count.set("—")
            self.var_duplicates.set("—")
            self._fill_tree(self.profile_tree, [])
            self._set_tree_columns(self.stats_tree, [])
            self._fill_tree(self.stats_tree, [])
            return
        self.var_records.set(str(len(self.session.current)))
        self.var_columns_count.set(str(len(self.session.current.columns)))
        self.var_duplicates.set(str(self.session.duplicate_count()))
        self._fill_tree(self.profile_tree, profile_data(self.session))
        stat_columns, stat_rows = stats_data(self.session)
        self._set_tree_columns(self.stats_tree, ["Statystyka", *stat_columns])
        self._fill_tree(self.stats_tree, stat_rows)

    def _refresh_cleaning_controls(self) -> None:
        if self.session is None:
            all_columns: list[str] = []
            numeric: list[str] = []
        else:
            all_columns = list(self.session.current.columns)
            numeric = numeric_columns(self.session)
        for combo, variable, values in (
            (self.combo_missing_column, self.var_missing_column, all_columns),
            (self.combo_dup_key, self.var_dup_key, all_columns),
            (self.combo_range_column, self.var_range_column, numeric),
            (self.combo_outlier_column, self.var_outlier_column, numeric),
        ):
            combo.configure(values=values)
            if variable.get() not in values:
                variable.set(values[0] if values else "")

    def _sync_constant_entry(self) -> None:
        if self.session is None or self.var_strategy.get() != "constant":
            self.entry_constant.configure(state=tk.DISABLED)
        else:
            self.entry_constant.configure(state=tk.NORMAL)

    def _chart_type(self) -> str:
        return CHART_TYPES.get(self.var_chart_type.get(), "histogram")

    def _set_combo_value(
        self, combo: ttk.Combobox, variable: tk.StringVar, values: list[str]
    ) -> None:
        combo.configure(values=values)
        if variable.get() not in values:
            variable.set(values[0] if values else "")

    def _refresh_chart_controls(self) -> None:
        if self.session is None:
            self._set_combo_value(self.combo_chart_column, self.var_chart_column, [])
            self._set_combo_value(self.combo_chart_x, self.var_chart_x, [])
            self._set_combo_value(self.combo_chart_y, self.var_chart_y, [])
            self._set_combo_value(self.combo_chart_value, self.var_chart_value, [])
            self._set_combo_value(self.combo_chart_by, self.var_chart_by, [])
            self._sync_chart_controls()
            return
        numeric = numeric_columns(self.session)
        categorical = categorical_columns(self.session)
        discrete = categorical + [
            column
            for column in numeric
            if int(self.session.current[column].nunique(dropna=True)) <= 30
        ]
        chart_type = self._chart_type()
        if chart_type in ("histogram", "box"):
            main_values = numeric
        elif chart_type == "bar":
            main_values = discrete
        else:
            main_values = []
        self._set_combo_value(self.combo_chart_column, self.var_chart_column, main_values)
        self._set_combo_value(self.combo_chart_x, self.var_chart_x, numeric)
        self._set_combo_value(self.combo_chart_y, self.var_chart_y, numeric)
        self._set_combo_value(
            self.combo_chart_value, self.var_chart_value, [NO_VALUE_LABEL, *numeric]
        )
        self._set_combo_value(
            self.combo_chart_by, self.var_chart_by, [NO_GROUP_LABEL, *categorical]
        )
        self._sync_chart_controls()

    def _sync_chart_controls(self) -> None:
        loaded = self.session is not None
        chart_type = self._chart_type()

        def combo_state(active: bool) -> str:
            return "readonly" if loaded and active else "disabled"

        self.combo_chart_type.configure(state=combo_state(True))
        self.combo_chart_column.configure(
            state=combo_state(chart_type in ("histogram", "box", "bar"))
        )
        self.combo_chart_x.configure(state=combo_state(chart_type == "scatter"))
        self.combo_chart_y.configure(state=combo_state(chart_type == "scatter"))
        self.combo_chart_value.configure(state=combo_state(chart_type == "bar"))
        self.combo_chart_by.configure(state=combo_state(chart_type == "box"))
        self.entry_chart_bins.configure(
            state=tk.NORMAL if loaded and chart_type == "histogram" else tk.DISABLED
        )
        self.btn_show_chart.configure(state=tk.NORMAL if loaded else tk.DISABLED)
        chart_ready = loaded and self.current_figure is not None
        self.btn_export_chart_png.configure(
            state=tk.NORMAL if chart_ready else tk.DISABLED
        )
        self.btn_export_chart_pdf.configure(
            state=tk.NORMAL if chart_ready else tk.DISABLED
        )

    def _parse_bins(self) -> int:
        text = self.var_chart_bins.get().strip()
        try:
            bins = int(text)
        except ValueError:
            raise ValueError(
                f"Liczba przedziałów histogramu musi być dodatnią liczbą całkowitą, otrzymano: '{text}'."
            ) from None
        if bins <= 0:
            raise ValueError(
                f"Liczba przedziałów histogramu musi być dodatnią liczbą całkowitą, otrzymano: '{text}'."
            )
        return bins

    def _clear_chart(self) -> None:
        if self.chart_canvas is not None:
            self.chart_canvas.get_tk_widget().destroy()
            self.chart_canvas = None
        self.current_figure = None
        self.var_chart_info.set(
            "Brak wykresu — wybierz typ i kolumny, a następnie Pokaż wykres."
        )
        self._sync_chart_controls()

    def _display_figure(self, figure: Figure, description: str) -> None:
        self._clear_chart()
        self.current_figure = figure
        self.chart_canvas = FigureCanvasTkAgg(figure, master=self.chart_frame)
        self.chart_canvas.draw()
        self.chart_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.var_chart_info.set(description)
        self._sync_chart_controls()

    def on_show_chart(self) -> None:
        if self.session is None:
            return
        chart_type = self._chart_type()
        try:
            if chart_type == "histogram":
                bins = self._parse_bins()
                figure = build_figure(
                    self.session, chart_type, column=self.var_chart_column.get(), bins=bins
                )
                description = (
                    f"Histogram: {self.var_chart_column.get()} (przedziały: {bins})"
                )
            elif chart_type == "scatter":
                figure = build_figure(
                    self.session,
                    chart_type,
                    x_column=self.var_chart_x.get(),
                    y_column=self.var_chart_y.get(),
                )
                description = (
                    f"Wykres punktowy: {self.var_chart_y.get()} względem "
                    f"{self.var_chart_x.get()}"
                )
            elif chart_type == "box":
                by_value = self.var_chart_by.get()
                by = None if by_value in ("", NO_GROUP_LABEL) else by_value
                figure = build_figure(
                    self.session, chart_type, column=self.var_chart_column.get(), by=by
                )
                description = f"Wykres pudełkowy: {self.var_chart_column.get()}"
                if by is not None:
                    description += f" wg {by}"
            elif chart_type == "bar":
                value = self.var_chart_value.get()
                value_column = None if value in ("", NO_VALUE_LABEL) else value
                figure = build_figure(
                    self.session,
                    chart_type,
                    column=self.var_chart_column.get(),
                    value_column=value_column,
                )
                if value_column is None:
                    description = (
                        f"Wykres słupkowy: liczebności wg {self.var_chart_column.get()}"
                    )
                else:
                    description = (
                        f"Wykres słupkowy: średnia {value_column} "
                        f"wg {self.var_chart_column.get()}"
                    )
            else:
                figure = build_figure(self.session, chart_type)
                description = "Macierz korelacji Pearsona (heatmapa)"
        except (ValueError, KeyError, TypeError) as exc:
            messagebox.showerror(
                "Nie można utworzyć wykresu",
                f"{exc}\n\nZmień wybór kolumn zgodnie z typem wykresu i spróbuj ponownie.",
            )
            self.var_status.set(f"Błąd wykresu: {exc}")
            return
        self._display_figure(figure, description)
        self.var_status.set(f"Wykres: {description}")

    def export_chart_to_path(self, path: Path) -> bool:
        if self.current_figure is None:
            messagebox.showwarning(
                "Brak wykresu",
                "Najpierw wygeneruj wykres przyciskiem Pokaż wykres.",
            )
            return False
        try:
            save_figure(self.current_figure, path)
        except (ValueError, OSError) as exc:
            messagebox.showerror(
                "Nie można zapisać wykresu",
                f"{exc}\n\nWybierz format PNG, PDF albo SVG i lokalizację z prawem zapisu.",
            )
            self.var_status.set(f"Błąd zapisu wykresu: {exc}")
            return False
        self.var_status.set(f"Zapisano wykres: {path}")
        return True

    def on_export_chart_clicked(self, chart_format: str) -> None:
        suffix = ".png" if chart_format == "png" else ".pdf"
        path = filedialog.asksaveasfilename(
            title=f"Zapisz wykres ({chart_format.upper()})",
            initialfile=f"wykres{suffix}",
            defaultextension=suffix,
            filetypes=[(f"Grafika {chart_format.upper()}", f"*{suffix}")],
        )
        if path:
            self.export_chart_to_path(Path(path))

    def export_csv_to_path(self, path: Path) -> bool:
        if self.session is None:
            return False
        try:
            self.session.current.to_csv(path, index=False)
        except OSError as exc:
            messagebox.showerror(
                "Nie można zapisać pliku CSV",
                f"{exc}\n\nWybierz lokalizację z prawem zapisu.",
            )
            self.var_status.set(f"Błąd zapisu CSV: {exc}")
            return False
        self.var_status.set(
            f"Zapisano oczyszczony zbiór: {path} ({len(self.session.current)} rekordów)."
        )
        return True

    def on_export_csv_clicked(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Zapisz oczyszczony zbiór CSV",
            initialfile="cleaned.csv",
            defaultextension=".csv",
            filetypes=[("Pliki CSV", "*.csv")],
        )
        if path:
            self.export_csv_to_path(Path(path))

    def export_report_to_path(self, path: Path) -> bool:
        if self.session is None:
            return False
        try:
            self.session.export_report(path)
        except OSError as exc:
            messagebox.showerror(
                "Nie można zapisać raportu zmian",
                f"{exc}\n\nWybierz lokalizację z prawem zapisu.",
            )
            self.var_status.set(f"Błąd zapisu raportu: {exc}")
            return False
        self.var_status.set(f"Zapisano raport zmian: {path}")
        return True

    def on_export_report_clicked(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Zapisz raport zmian",
            initialfile="audit_report.txt",
            defaultextension=".txt",
            filetypes=[("Pliki tekstowe", "*.txt")],
        )
        if path:
            self.export_report_to_path(Path(path))

    def _parse_optional_float(self, text: str, label: str) -> float | None:
        stripped = text.strip()
        if not stripped:
            return None
        try:
            return float(stripped)
        except ValueError:
            raise ValueError(
                f"Pole {label} musi być liczbą, otrzymano: '{text}'. "
                "Popraw wartość i spróbuj ponownie."
            ) from None

    def _parse_range(self) -> tuple[float | None, float | None]:
        min_val = self._parse_optional_float(self.var_range_min.get(), "Min")
        max_val = self._parse_optional_float(self.var_range_max.get(), "Max")
        if min_val is None and max_val is None:
            raise ValueError("Podaj co najmniej jedną granicę zakresu (min lub max).")
        if min_val is not None and max_val is not None and min_val > max_val:
            raise ValueError(
                f"Granica min ({min_val}) nie może być większa od max ({max_val})."
            )
        return min_val, max_val

    def _parse_iqr_factor(self) -> float:
        text = self.var_iqr_factor.get().strip()
        try:
            factor = float(text)
        except ValueError:
            raise ValueError(
                f"Współczynnik IQR musi być liczbą dodatnią, otrzymano: '{text}'."
            ) from None
        if factor <= 0:
            raise ValueError(
                f"Współczynnik IQR musi być liczbą dodatnią, otrzymano: '{text}'."
            )
        return factor

    def on_drop_missing_rows(self) -> None:
        column = self.var_missing_column.get()
        self._apply(lambda session: drop_rows_with_missing(session, column))

    def on_impute_missing(self) -> None:
        if self.session is None:
            return
        column = self.var_missing_column.get()
        strategy = self.var_strategy.get()
        constant_value: object = None
        if strategy == "constant":
            text = self.var_constant.get().strip()
            if not text:
                messagebox.showerror(
                    "Brak wartości stałej",
                    "Dla strategii imputacji stałą podaj wartość w polu Stała.",
                )
                return
            try:
                constant_value = float(text)
            except ValueError:
                constant_value = text
        self._apply(
            lambda session: impute_missing(
                session, column, strategy=strategy, constant_value=constant_value
            )
        )

    def on_drop_exact_duplicates(self) -> None:
        self._apply(lambda session: session.drop_exact_duplicates())

    def on_drop_duplicates_by_key(self) -> None:
        key = self.var_dup_key.get()
        self._apply(lambda session: session.drop_duplicates_by_key(key))

    def on_check_range(self) -> None:
        if self.session is None:
            return
        column = self.var_range_column.get()
        try:
            min_val, max_val = self._parse_range()
        except ValueError as exc:
            messagebox.showerror("Nieprawidłowy zakres", str(exc))
            self.var_status.set(f"Błąd zakresu: {exc}")
            return
        self._apply(
            lambda session: apply_range_rule(session, column, min_val, max_val)
        )

    def on_drop_range_violations(self) -> None:
        if self.session is None:
            return
        column = self.var_range_column.get()
        try:
            min_val, max_val = self._parse_range()
        except ValueError as exc:
            messagebox.showerror("Nieprawidłowy zakres", str(exc))
            self.var_status.set(f"Błąd zakresu: {exc}")
            return
        self._apply(
            lambda session: drop_range_violations(session, column, min_val, max_val)
        )

    def _outlier_factor_or_none(self) -> float | None:
        try:
            return self._parse_iqr_factor()
        except ValueError as exc:
            messagebox.showerror("Nieprawidłowy współczynnik IQR", str(exc))
            self.var_status.set(f"Błąd współczynnika IQR: {exc}")
            return None

    def on_detect_outliers(self) -> None:
        factor = self._outlier_factor_or_none()
        if factor is None:
            return
        column = self.var_outlier_column.get()
        self._apply(lambda session: detect_outliers(session, column, factor=factor))

    def on_mark_outliers(self) -> None:
        factor = self._outlier_factor_or_none()
        if factor is None:
            return
        column = self.var_outlier_column.get()
        self._apply(lambda session: mark_outliers(session, column, factor=factor))

    def on_clip_outliers(self) -> None:
        factor = self._outlier_factor_or_none()
        if factor is None:
            return
        column = self.var_outlier_column.get()
        self._apply(lambda session: clip_outliers(session, column, factor=factor))

    def on_drop_outliers(self) -> None:
        factor = self._outlier_factor_or_none()
        if factor is None:
            return
        column = self.var_outlier_column.get()
        self._apply(lambda session: drop_outliers(session, column, factor=factor))

    def _fill_tree(self, tree: ttk.Treeview, rows: list[list[str]]) -> None:
        for item in tree.get_children():
            tree.delete(item)
        for index, row in enumerate(rows):
            tree.insert("", tk.END, iid=str(index), values=row)

    def on_load_clicked(self) -> None:
        path = filedialog.askopenfilename(
            title="Wybierz plik CSV",
            filetypes=[("Pliki CSV", "*.csv"), ("Wszystkie pliki", "*.*")],
        )
        if path:
            self.load_from_path(Path(path))

    def load_from_path(self, path: Path) -> bool:
        try:
            session = DataSession.from_csv(path)
        except (FileNotFoundError, ValueError, OSError) as exc:
            messagebox.showerror(
                "Nie można wczytać pliku",
                f"{exc}\n\nWybierz poprawny plik CSV (separator: przecinek lub średnik).",
            )
            self.var_status.set(f"Błąd wczytywania pliku: {exc}")
            return False
        self.session = session
        self._clear_chart()
        self.var_file.set(f"Plik: {path}")
        self._refresh_all()
        self.var_status.set(
            f"Wczytano {path.name}: {len(session.current)} rekordów, "
            f"{len(session.current.columns)} kolumn."
        )
        return True

    def on_reset_clicked(self) -> None:
        if self.session is None:
            return
        entry = self.session.reset()
        self._clear_chart()
        self._refresh_all()
        self.var_status.set(
            f"Przywrócono dane surowe: {entry.before} -> {entry.after} rekordów."
        )

    def _apply(self, operation: Callable[[DataSession], AuditEntry]) -> None:
        if self.session is None:
            return
        try:
            entry = operation(self.session)
        except (ValueError, KeyError) as exc:
            messagebox.showerror("Nie można wykonać operacji", str(exc))
            self.var_status.set(f"Błąd operacji: {exc}")
            return
        self._refresh_all()
        self.var_status.set(
            f"{entry.operation}: {entry.before} -> {entry.after} | {entry.params}"
        )


def main() -> None:
    root = tk.Tk()
    DataStudioApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
