from __future__ import annotations

import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from src.session import DataSession
from src.gui import (
    DataStudioApp,
    audit_data,
    preview_data,
    profile_data,
    stats_data,
)

TEST_DATA_DIR = Path(__file__).resolve().parent / "test_data_files"


def make_session() -> DataSession:
    return DataSession(
        pd.DataFrame(
            {
                "a": [1.0, 2.0, None, 100.0, 1.0],
                "b": ["x", "y", "x", "y", "x"],
            }
        )
    )


class TestGuiDataHelpers(unittest.TestCase):
    def test_none_session_returns_empty_data(self):
        self.assertEqual(preview_data(None), ([], []))
        self.assertEqual(profile_data(None), [])
        self.assertEqual(stats_data(None), ([], []))
        self.assertEqual(audit_data(None), [])

    def test_preview_data_limits_rows_and_blanks_missing(self):
        columns, rows = preview_data(make_session(), limit=2)
        self.assertEqual(columns, ["a", "b"])
        self.assertEqual(len(rows), 2)
        _, all_rows = preview_data(make_session())
        self.assertEqual(all_rows[2][0], "")

    def test_profile_data_has_required_fields(self):
        rows = profile_data(make_session())
        by_column = {row[0]: row for row in rows}
        self.assertEqual(by_column["a"][2], "1")
        self.assertIn(by_column["b"][1], ("str", "object"))

    def test_stats_data_numeric_columns_only(self):
        columns, rows = stats_data(make_session())
        self.assertEqual(columns, ["a"])
        self.assertEqual(rows[0][0], "count")

    def test_audit_data_reflects_operations(self):
        session = make_session()
        session.drop_exact_duplicates()
        rows = audit_data(session)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][1], "drop_exact_duplicates")


class TestGuiApp(unittest.TestCase):
    def setUp(self):
        import tkinter as tk

        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Brak dostępnego display dla Tkinter: {exc}")
        self.root.withdraw()
        self.app = DataStudioApp(self.root)
        self.tmp = tempfile.TemporaryDirectory()
        self.csv_path = Path(self.tmp.name) / "dane.csv"
        self.csv_path.write_text(
            "a;b\n1;x\n2;y\n;x\n100;y\n1;x\n", encoding="utf-8"
        )

    def tearDown(self):
        self.tmp.cleanup()
        self.root.destroy()

    def test_load_csv_populates_preview_profile_and_controls(self):
        self.assertTrue(self.app.load_from_path(self.csv_path))
        self.assertEqual(len(self.app.preview_tree.get_children()), 5)
        self.assertEqual(len(self.app.profile_tree.get_children()), 2)
        self.assertEqual(self.app.combo_range_column.get(), "a")
        self.assertIn("Wczytano", self.app.var_status.get())

    def test_bad_file_does_not_close_app_and_keeps_state(self):
        self.assertTrue(self.app.load_from_path(self.csv_path))
        with patch("tkinter.messagebox.showerror") as shown:
            result = self.app.load_from_path(Path(self.tmp.name) / "nie_ma.csv")
        self.assertFalse(result)
        shown.assert_called_once()
        self.assertIsNotNone(self.app.session)
        self.assertTrue(self.app.load_from_path(self.csv_path))

    def test_cleaning_handlers_update_session_and_audit(self):
        self.assertTrue(self.app.load_from_path(self.csv_path))
        self.app.var_missing_column.set("a")
        self.app.var_strategy.set("median")
        self.app.on_impute_missing()
        self.assertFalse(self.app.session.current["a"].isna().any())

        self.app.on_drop_exact_duplicates()
        self.assertEqual(len(self.app.session.current), 4)

        self.app.var_range_column.set("a")
        self.app.var_range_min.set("0")
        self.app.var_range_max.set("50")
        self.app.on_check_range()
        self.assertEqual(self.app.session.audit_log[-1].params["violations"], 1)
        self.assertEqual(len(self.app.session.current), 4)

        self.app.on_drop_range_violations()
        self.assertEqual(len(self.app.session.current), 3)
        self.assertGreaterEqual(len(self.app.audit_tree.get_children()), 4)

    def test_outlier_handlers_and_invalid_factor(self):
        self.assertTrue(self.app.load_from_path(self.csv_path))
        self.app.var_outlier_column.set("a")
        self.app.var_iqr_factor.set("abc")
        with patch("tkinter.messagebox.showerror") as shown:
            self.app.on_detect_outliers()
        shown.assert_called_once()
        self.assertEqual(self.app.session.audit_log, [])

        self.app.var_iqr_factor.set("1.5")
        self.app.on_detect_outliers()
        self.assertEqual(self.app.session.audit_log[-1].operation, "detect_outliers")

        self.app.on_mark_outliers()
        self.assertIn("a_outlier", self.app.session.current.columns)
        self.assertIn("a_outlier", list(self.app.combo_missing_column.cget("values")))

    def test_reset_restores_raw_data(self):
        self.assertTrue(self.app.load_from_path(self.csv_path))
        self.app.on_drop_exact_duplicates()
        self.assertEqual(len(self.app.session.current), 4)
        self.app.on_reset_clicked()
        self.assertEqual(len(self.app.session.current), 5)
        pd.testing.assert_frame_equal(self.app.session.current, self.app.session.raw)


class TestGuiChartsAndExport(unittest.TestCase):
    def setUp(self):
        import tkinter as tk

        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Brak dostępnego display dla Tkinter: {exc}")
        self.root.withdraw()
        self.app = DataStudioApp(self.root)
        self.tmp = tempfile.TemporaryDirectory()
        self.csv_path = Path(self.tmp.name) / "dane.csv"
        self.csv_path.write_text(
            "a;b;k\n1;2;x\n2;4;y\n3;6;x\n4;8;y\n5;10;x\n6;12;y\n",
            encoding="utf-8",
        )
        self.assertTrue(self.app.load_from_path(self.csv_path))

    def tearDown(self):
        self.tmp.cleanup()
        self.root.destroy()

    def _show(self, chart_type: str) -> None:
        self.app.var_chart_type.set(chart_type)
        self.app._refresh_chart_controls()
        self.app.on_show_chart()

    def test_show_histogram_embeds_canvas(self):
        self.app.var_chart_column.set("a")
        self._show("Histogram")
        self.assertIsNotNone(self.app.current_figure)
        self.assertEqual(len(self.app.chart_frame.winfo_children()), 1)
        self.assertIn("Histogram: a", self.app.var_chart_info.get())

    def test_redraw_replaces_previous_canvas(self):
        self.app.var_chart_column.set("b")
        self._show("Histogram")
        first = self.app.current_figure
        self._show("Korelacja (heatmapa)")
        self.assertIsNot(self.app.current_figure, first)
        self.assertEqual(len(self.app.chart_frame.winfo_children()), 1)

    def test_scatter_controls_enabled_per_type(self):
        self.app.var_chart_type.set("Wykres punktowy")
        self.app._refresh_chart_controls()
        self.assertEqual(str(self.app.combo_chart_x.cget("state")), "readonly")
        self.assertEqual(str(self.app.combo_chart_y.cget("state")), "readonly")
        self.assertEqual(str(self.app.combo_chart_column.cget("state")), "disabled")
        self.app.var_chart_x.set("a")
        self.app.var_chart_y.set("b")
        self.app.on_show_chart()
        self.assertIn("Wykres punktowy", self.app.var_chart_info.get())

    def test_invalid_chart_column_blocked_and_keeps_previous(self):
        self.app.var_chart_column.set("a")
        self._show("Histogram")
        previous = self.app.current_figure
        with patch("tkinter.messagebox.showerror") as shown:
            self.app.var_chart_column.set("k")
            self.app.on_show_chart()
        shown.assert_called_once()
        self.assertIs(self.app.current_figure, previous)

    def test_invalid_bins_blocked(self):
        self.app.var_chart_column.set("a")
        self.app.var_chart_bins.set("abc")
        with patch("tkinter.messagebox.showerror") as shown:
            self._show("Histogram")
        shown.assert_called_once()
        self.assertIsNone(self.app.current_figure)

    def test_bar_counts_and_mean_by_category(self):
        self.app.var_chart_column.set("k")
        self._show("Wykres słupkowy")
        self.assertIn("liczebności", self.app.var_chart_info.get())
        self.app.var_chart_value.set("a")
        self.app.on_show_chart()
        self.assertIn("średnia a", self.app.var_chart_info.get())

    def test_export_chart_png_and_pdf(self):
        self.app.var_chart_column.set("a")
        self._show("Histogram")
        png_path = Path(self.tmp.name) / "wykres.png"
        pdf_path = Path(self.tmp.name) / "wykres.pdf"
        self.assertTrue(self.app.export_chart_to_path(png_path))
        self.assertTrue(self.app.export_chart_to_path(pdf_path))
        self.assertTrue(png_path.read_bytes().startswith(b"\x89PNG"))
        self.assertTrue(pdf_path.read_bytes().startswith(b"%PDF"))

    def test_export_chart_bad_suffix_blocked(self):
        self.app.var_chart_column.set("a")
        self._show("Histogram")
        with patch("tkinter.messagebox.showerror") as shown:
            result = self.app.export_chart_to_path(Path(self.tmp.name) / "wykres.gif")
        self.assertFalse(result)
        shown.assert_called_once()

    def test_export_csv_is_reloadable(self):
        self.app.on_drop_exact_duplicates()
        out = Path(self.tmp.name) / "cleaned.csv"
        self.assertTrue(self.app.export_csv_to_path(out))
        reloaded = DataSession.from_csv(out)
        self.assertEqual(list(reloaded.current.columns), ["a", "b", "k"])
        self.assertEqual(len(reloaded.current), len(self.app.session.current))

    def test_export_report_contains_audit_entries(self):
        self.app.on_drop_exact_duplicates()
        out = Path(self.tmp.name) / "audit_report.txt"
        self.assertTrue(self.app.export_report_to_path(out))
        content = out.read_text(encoding="utf-8")
        self.assertIn("RAPORT ZMIAN", content)
        self.assertIn("drop_exact_duplicates", content)

    def test_loading_new_file_clears_chart(self):
        self.app.var_chart_column.set("a")
        self._show("Histogram")
        self.assertIsNotNone(self.app.current_figure)
        self.assertTrue(self.app.load_from_path(self.csv_path))
        self.assertIsNone(self.app.current_figure)
        self.assertEqual(len(self.app.chart_frame.winfo_children()), 0)


if __name__ == "__main__":
    unittest.main()
