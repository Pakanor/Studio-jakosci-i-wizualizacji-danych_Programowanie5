from __future__ import annotations

import sys
from pathlib import Path
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from matplotlib.figure import Figure

from src.session import DataSession
from src.visualization import (
    bar_figure,
    box_figure,
    build_figure,
    categorical_columns,
    correlation_figure,
    correlation_interpretation,
    correlation_matrix,
    export_figure,
    histogram_figure,
    numeric_columns,
    save_figure,
    scatter_figure,
    strongest_correlations,
)


def make_session() -> DataSession:
    df = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "b": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
            "c": [6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
            "k": ["x", "y", "x", "y", "x", "y"],
            "const": [7.0] * 6,
            "with_na": [1.0, None, 3.0, 4.0, None, 6.0],
        }
    )
    return DataSession(df)


class TestChartFigures(unittest.TestCase):
    def test_histogram_returns_figure_with_labels(self):
        fig = histogram_figure(make_session(), "a")
        self.assertIsInstance(fig, Figure)
        ax = fig.axes[0]
        self.assertIn("a", ax.get_title())
        self.assertEqual(ax.get_xlabel(), "a")
        self.assertEqual(ax.get_ylabel(), "Liczba rekordów")

    def test_histogram_text_column_blocked(self):
        with self.assertRaises(ValueError):
            histogram_figure(make_session(), "k")

    def test_histogram_constant_column_blocked(self):
        with self.assertRaises(ValueError):
            histogram_figure(make_session(), "const")

    def test_histogram_missing_column_blocked(self):
        with self.assertRaises(ValueError):
            histogram_figure(make_session(), "nie_ma")

    def test_histogram_bad_bins_blocked(self):
        with self.assertRaises(ValueError):
            histogram_figure(make_session(), "a", bins=0)

    def test_scatter_returns_figure_with_labels(self):
        fig = scatter_figure(make_session(), "a", "b")
        self.assertIsInstance(fig, Figure)
        ax = fig.axes[0]
        self.assertEqual(ax.get_xlabel(), "a")
        self.assertEqual(ax.get_ylabel(), "b")

    def test_scatter_same_column_blocked(self):
        with self.assertRaises(ValueError):
            scatter_figure(make_session(), "a", "a")

    def test_scatter_text_column_blocked(self):
        with self.assertRaises(ValueError):
            scatter_figure(make_session(), "a", "k")

    def test_box_returns_figure_with_labels(self):
        fig = box_figure(make_session(), "a")
        self.assertIsInstance(fig, Figure)
        self.assertEqual(fig.axes[0].get_ylabel(), "a")

    def test_box_grouped_by_category(self):
        fig = box_figure(make_session(), "a", by="k")
        ax = fig.axes[0]
        self.assertEqual(ax.get_xlabel(), "k")
        self.assertEqual(ax.get_ylabel(), "a")

    def test_box_text_column_blocked(self):
        with self.assertRaises(ValueError):
            box_figure(make_session(), "k")

    def test_bar_counts_categorical(self):
        fig = bar_figure(make_session(), "k")
        ax = fig.axes[0]
        self.assertEqual(ax.get_xlabel(), "k")
        heights = sorted(float(p.get_height()) for p in ax.patches)
        self.assertEqual(heights, [3.0, 3.0])

    def test_bar_mean_by_category(self):
        fig = bar_figure(make_session(), "k", value_column="a")
        ax = fig.axes[0]
        self.assertIn("Średnia", ax.get_ylabel())
        heights = sorted(float(p.get_height()) for p in ax.patches)

        self.assertEqual(heights, [3.0, 4.0])

    def test_bar_continuous_numeric_without_value_blocked(self):
        s = DataSession(pd.DataFrame({"a": [float(i) for i in range(100)]}))
        with self.assertRaises(ValueError):
            bar_figure(s, "a")

    def test_charts_do_not_mutate_session(self):
        s = make_session()
        before = s.current.copy(deep=True)
        histogram_figure(s, "a")
        scatter_figure(s, "a", "b")
        box_figure(s, "a", by="k")
        bar_figure(s, "k", value_column="a")
        correlation_figure(s)
        pd.testing.assert_frame_equal(s.current, before)
        self.assertEqual(s.audit_log, [])

    def test_column_kind_lists(self):
        s = make_session()
        self.assertEqual(numeric_columns(s), ["a", "b", "c", "const", "with_na"])
        self.assertEqual(categorical_columns(s), ["k"])


class TestBuildFigure(unittest.TestCase):
    def test_each_type_dispatches(self):
        s = make_session()
        self.assertIsInstance(build_figure(s, "histogram", column="a"), Figure)
        self.assertIsInstance(
            build_figure(s, "scatter", x_column="a", y_column="b"), Figure
        )
        self.assertIsInstance(build_figure(s, "box", column="a"), Figure)
        self.assertIsInstance(build_figure(s, "bar", column="k"), Figure)
        self.assertIsInstance(build_figure(s, "correlation"), Figure)

    def test_unknown_type_blocked(self):
        with self.assertRaises(ValueError):
            build_figure(make_session(), "pie", column="a")

    def test_missing_required_params_blocked(self):
        s = make_session()
        with self.assertRaises(ValueError):
            build_figure(s, "histogram")
        with self.assertRaises(ValueError):
            build_figure(s, "scatter", x_column="a")


class TestCorrelation(unittest.TestCase):
    def test_matrix_only_variable_numeric(self):
        matrix = correlation_matrix(make_session())
        self.assertNotIn("k", matrix.columns)
        self.assertNotIn("const", matrix.columns)
        self.assertAlmostEqual(float(matrix.loc["a", "b"]), 1.0, places=6)
        self.assertAlmostEqual(float(matrix.loc["a", "c"]), -1.0, places=6)

    def test_matrix_needs_two_numeric_columns(self):
        s = DataSession(pd.DataFrame({"k": ["x", "y"], "n": [1.0, 2.0]}))
        with self.assertRaises(ValueError):
            correlation_matrix(s)

    def test_strongest_correlations_sorted(self):
        strongest = strongest_correlations(make_session(), top_n=2)
        self.assertEqual(len(strongest), 2)
        self.assertTrue((strongest["abs_r"] >= strongest["abs_r"].iloc[1]).all())

    def test_figure_is_heatmap(self):
        fig = correlation_figure(make_session())
        self.assertIsInstance(fig, Figure)
        self.assertIn("korelacji", fig.axes[0].get_title().lower())

    def test_interpretation_disclaims_causality(self):
        text = correlation_interpretation(make_session())
        self.assertIn("nie oznacza przyczynowości", text)
        self.assertIn("r = 1.00", text)


class TestExport(unittest.TestCase):
    def test_save_png_and_pdf(self):
        fig = histogram_figure(make_session(), "a")
        with tempfile.TemporaryDirectory() as tmp:
            stem = Path(tmp) / "nested" / "hist"
            saved = export_figure(fig, stem)
            self.assertEqual([p.suffix for p in saved], [".png", ".pdf"])
            for path in saved:
                self.assertTrue(path.exists())
                self.assertGreater(path.stat().st_size, 0)
            self.assertTrue(saved[0].read_bytes().startswith(b"\x89PNG"))
            self.assertTrue(saved[1].read_bytes().startswith(b"%PDF"))

    def test_save_svg(self):
        fig = histogram_figure(make_session(), "a")
        with tempfile.TemporaryDirectory() as tmp:
            out = save_figure(fig, Path(tmp) / "hist.svg")
            self.assertTrue(out.exists())
            self.assertIn("<svg", out.read_text(encoding="utf-8")[:2000])

    def test_bad_suffix_blocked(self):
        fig = histogram_figure(make_session(), "a")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                save_figure(fig, Path(tmp) / "hist.gif")


if __name__ == "__main__":
    unittest.main()
