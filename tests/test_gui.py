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


if __name__ == "__main__":
    unittest.main()
