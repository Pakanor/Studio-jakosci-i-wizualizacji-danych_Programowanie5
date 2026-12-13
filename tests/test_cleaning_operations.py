from __future__ import annotations

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from src.session import DataSession
from src.cleaning import (
    apply_range_rule,
    clip_outliers,
    detect_outliers,
    drop_outliers,
    drop_range_violations,
    impute_missing,
    mark_outliers,
)

MESSY_CSV = Path(__file__).resolve().parent / "test_data_files" / "messy.csv"


def make_session() -> DataSession:
    df = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 100.0, None, 1.0],
            "b": ["x", "y", "x", "y", "x", "x"],
        }
    )
    return DataSession(df)


class TestRangeViolationRemoval(unittest.TestCase):
    def test_drop_range_violations_removes_only_violating_rows(self):
        session = make_session()
        entry = drop_range_violations(session, "a", 0.0, 50.0)
        self.assertEqual(entry.params["violations"], 1)
        self.assertEqual((entry.before, entry.after), (6, 5))
        self.assertFalse((session.current["a"] > 50).any())

    def test_drop_range_violations_requires_a_bound(self):
        with self.assertRaises(ValueError):
            drop_range_violations(make_session(), "a", None, None)

    def test_drop_range_violations_rejects_inverted_range(self):
        with self.assertRaises(ValueError):
            drop_range_violations(make_session(), "a", 10.0, 1.0)

    def test_drop_range_violations_text_column_raises(self):
        with self.assertRaises(ValueError):
            drop_range_violations(make_session(), "b", 0.0, 1.0)


class TestOutlierActions(unittest.TestCase):
    def test_drop_outliers_removes_outlier_row(self):
        session = make_session()
        entry = drop_outliers(session, "a")
        self.assertEqual(entry.params["outliers"], 1)
        self.assertEqual(entry.after, entry.before - 1)
        self.assertEqual(len(session.raw), 6)

    def test_clip_outliers_caps_value_at_upper_bound(self):
        session = make_session()
        entry = clip_outliers(session, "a")
        self.assertEqual(entry.params["outliers"], 1)
        self.assertEqual(entry.before, entry.after)
        self.assertEqual(float(session.current["a"].max()), entry.params["upper"])

    def test_mark_outliers_adds_bool_column(self):
        session = make_session()
        entry = mark_outliers(session, "a")
        self.assertEqual(entry.params["marker_column"], "a_outlier")
        self.assertEqual(int(session.current["a_outlier"].sum()), 1)
        self.assertTrue(bool(session.current.loc[3, "a_outlier"]))

    def test_outlier_actions_reject_nonpositive_factor(self):
        for action in (drop_outliers, clip_outliers, mark_outliers):
            with self.assertRaises(ValueError):
                action(make_session(), "a", factor=0.0)

    def test_outlier_actions_reject_text_column(self):
        for action in (drop_outliers, clip_outliers, mark_outliers):
            with self.assertRaises(ValueError):
                action(make_session(), "b")

    def test_outlier_actions_missing_column_raises(self):
        with self.assertRaises(KeyError):
            drop_outliers(make_session(), "nope")


class TestMessyFixtureFile(unittest.TestCase):
    def test_profile_counts_on_messy_file(self):
        session = DataSession.from_csv(MESSY_CSV)
        profile = session.profile()
        self.assertEqual(len(session.current), 6)
        self.assertEqual(int(profile.loc["id", "missing"]), 1)
        self.assertEqual(int(profile.loc["score", "missing"]), 1)
        self.assertEqual(session.duplicate_count(), 1)

    def test_full_pipeline_on_messy_file(self):
        session = DataSession.from_csv(MESSY_CSV)
        dup_entry = session.drop_exact_duplicates()
        self.assertEqual((dup_entry.before, dup_entry.after), (6, 5))

        impute_entry = impute_missing(session, "score", strategy="median")
        self.assertEqual((impute_entry.before, impute_entry.after), (1, 0))

        range_entry = apply_range_rule(session, "age", 0.0, 120.0)
        self.assertEqual(range_entry.params["violations"], 1)
        self.assertEqual(len(session.current), 5)

        outlier_entry = detect_outliers(session, "score")
        self.assertEqual(outlier_entry.params["outliers"], 1)

        operations = [entry.operation for entry in session.audit_log]
        self.assertEqual(
            operations,
            [
                "drop_exact_duplicates",
                "impute_missing",
                "apply_range_rule",
                "detect_outliers",
            ],
        )

    def test_drop_duplicates_by_key_keeps_first_per_id(self):
        session = DataSession.from_csv(MESSY_CSV)
        entry = session.drop_duplicates_by_key("id")
        self.assertEqual((entry.before, entry.after), (6, 4))
        self.assertEqual(entry.params["key"], "id")


if __name__ == "__main__":
    unittest.main()
