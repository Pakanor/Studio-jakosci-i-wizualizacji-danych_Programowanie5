from __future__ import annotations

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd 

from src.session import DataSession  
from src.cleaning import (  
    drop_rows_with_missing,
    impute_missing,
    apply_range_rule,
    detect_outliers,
)

TEST_DIR = Path(__file__).resolve().parent / "test_data_files"


def make_session() -> DataSession:
    df = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 100.0, None, 1.0],
            "b": ["x", "y", "x", None, "y", "x"],
            "c": [10, 20, 10, 30, 10, 10],
        }
    )
    return DataSession(df)


class TestDataSession(unittest.TestCase):
    def test_from_csv_comma(self):
        s = DataSession.from_csv(TEST_DIR / "small_comma.csv")
        self.assertEqual(len(s.current.columns), 4)
        self.assertGreater(len(s.current), 0)

    def test_from_csv_semicolon(self):
        s = DataSession.from_csv(TEST_DIR / "small_semicolon.csv")
        self.assertEqual(len(s.current.columns), 4)

    def test_from_csv_nonexistent_raises(self):
        with self.assertRaises(FileNotFoundError):
            DataSession.from_csv(TEST_DIR / "nieistnieje.csv")

    def test_from_csv_empty_raises(self):
        empty = TEST_DIR / "empty.csv"
        empty.write_text("", encoding="utf-8")
        try:
            with self.assertRaises(ValueError):
                DataSession.from_csv(empty)
        finally:
            empty.unlink(missing_ok=True)

    def test_raw_immutable_after_current_modification(self):
        s = make_session()
        raw_copy = s.raw.copy(deep=True)
        s.current.iloc[0, 0] = 999
        pd.testing.assert_frame_equal(s.raw, raw_copy)

    def test_profile_has_required_columns(self):
        s = make_session()
        prof = s.profile()
        for col in ("dtype", "missing", "missing_pct", "unique"):
            self.assertIn(col, prof.columns)
        self.assertEqual(prof.loc["a", "missing"], 1)

    def test_drop_exact_duplicates_removes_only_full_dups(self):
        s = make_session()
        before = len(s.current)
        entry = s.drop_exact_duplicates()
        # wiersz 0 i 5 są duplikatami pełnymi (1.0, x, 10)
        self.assertEqual(entry.before, before)
        self.assertEqual(entry.after, before - 1)
        self.assertEqual(len(s.audit_log), 1)
        self.assertEqual(s.audit_log[0].operation, "drop_exact_duplicates")

    def test_iqr_mask_detects_outlier(self):
        s = make_session()
        mask = s.iqr_mask("a")
        self.assertTrue(mask.iloc[3])  # 100 to outlier
        self.assertEqual(int(mask.sum()), 1)

    def test_iqr_mask_constant_column_returns_all_false(self):
        s = make_session()
        df_const = pd.DataFrame({"k": [5.0, 5.0, 5.0]})
        s2 = DataSession(df_const)
        mask = s2.iqr_mask("k")
        self.assertFalse(mask.any())

    def test_range_violation_detects_and_does_not_modify(self):
        s = make_session()
        before = s.current.copy(deep=True)
        entry = apply_range_rule(s, "a", 0.0, 50.0)
        self.assertEqual(entry.params["violations"], 1)  # 100 poza zakresem
        pd.testing.assert_frame_equal(s.current, before)  # bez modyfikacji

    def test_detect_outliers_detects_and_does_not_modify(self):
        s = make_session()
        before = s.current.copy(deep=True)
        entry = detect_outliers(s, "a")
        self.assertEqual(entry.params["outliers"], 1)
        pd.testing.assert_frame_equal(s.current, before)

    def test_reset_restores_raw(self):
        s = make_session()
        s.current.iloc[0, 0] = 999
        entry = s.reset()
        pd.testing.assert_frame_equal(s.current, s.raw)
        self.assertEqual(entry.operation, "reset")

    def test_export_report_creates_file(self):
        s = make_session()
        s.drop_exact_duplicates()
        out = TEST_DIR / "tmp_audit_report.txt"
        try:
            s.export_report(out)
            self.assertTrue(out.exists())
            content = out.read_text(encoding="utf-8")
            self.assertIn("RAPORT ZMIAN", content)
        finally:
            out.unlink(missing_ok=True)


class TestCleaning(unittest.TestCase):
    def test_drop_rows_with_missing(self):
        s = make_session()
        entry = drop_rows_with_missing(s, "a")
        self.assertEqual(entry.after, entry.before - 1)
        self.assertFalse(s.current["a"].isna().any())

    def test_impute_median_numeric(self):
        s = make_session()
        entry = impute_missing(s, "a", strategy="median")
        self.assertFalse(s.current["a"].isna().any())
        self.assertEqual(entry.after, 0)  # zero braków po

    def test_impute_mode_text(self):
        s = make_session()
        entry = impute_missing(s, "b", strategy="mode")
        self.assertFalse(s.current["b"].isna().any())

    def test_impute_constant(self):
        s = make_session()
        entry = impute_missing(s, "b", strategy="constant", constant_value="BRAK")
        self.assertTrue((s.current["b"] == "BRAK").any())
        self.assertFalse(s.current["b"].isna().any())

    def test_impute_no_missing_no_change(self):
        s = DataSession(pd.DataFrame({"a": [1.0, 2.0, 3.0]}))
        entry = impute_missing(s, "a", strategy="median")
        self.assertEqual(entry.before, entry.after)

    def test_impute_unknown_strategy_raises(self):
        s = make_session()
        with self.assertRaises(ValueError):
            impute_missing(s, "a", strategy="bogus")  # type: ignore[arg-type]

    def test_column_missing_raises(self):
        s = make_session()
        with self.assertRaises(KeyError):
            drop_rows_with_missing(s, "niema_takiej_kolumny")


if __name__ == "__main__":
    unittest.main()
