"""Unit tests for export_dashboard_data.py and portable_path."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import DATA_DIR, portable_path, stocks
from export_dashboard_data import clean, search
from grid_search import remainder_weight_grid


class ExportDashboardDataTests(unittest.TestCase):
    def test_zero_volatility_yields_nan_sharpe_not_inf(self):
        dates = pd.bdate_range("2025-01-02", periods=20)
        # Constant positive log return > risk-free rate gives vol == 0; Sharpe must be NaN, not +inf.
        train = pd.DataFrame({s: np.full(20, 0.001) for s in stocks}, index=dates)
        grid = remainder_weight_grid(4, 0.25, 0.25, 0.25)
        results = search(train, grid, rf=0.02, conf=0.95, method="historical")
        self.assertTrue(results["Sharpe"].isna().all())
        self.assertFalse(np.isinf(results["Sharpe"]).any())

    def test_zero_vol_group_does_not_beat_finite_sharpe(self):
        rng = np.random.default_rng(12)
        dates = pd.bdate_range("2025-01-02", periods=30)
        data = {s: np.full(30, 0.002) for s in stocks[:4]}
        data[stocks[4]] = rng.normal(0.001, 0.01, 30)
        data[stocks[5]] = rng.normal(0.001, 0.01, 30)
        train = pd.DataFrame(data, index=dates)
        grid = remainder_weight_grid(4, 0.25, 0.25, 0.25)
        results = search(train, grid, rf=0.02, conf=0.95, method="historical")
        top = results.sort_values("Sharpe", ascending=False, kind="stable", na_position="last").iloc[0]
        self.assertTrue(np.isfinite(top["Sharpe"]))
        self.assertNotEqual(top["Group"], "+".join(stocks[:4]))

    def test_clean_converts_nonfinite_floats_to_none(self):
        payload = {"a": float("nan"), "b": float("inf"), "c": np.float64(0.1234567), "d": np.int64(5)}
        self.assertEqual(clean(payload), {"a": None, "b": None, "c": 0.123457, "d": 5})

    def test_portable_path_uses_relative_posix_inside_repo_and_name_outside(self):
        self.assertEqual(portable_path(DATA_DIR / "daily_returns.csv"), "data/daily_returns.csv")
        outside = Path(DATA_DIR.anchor) / "outside_dir" / "sample.csv"
        self.assertEqual(portable_path(outside), "sample.csv")


if __name__ == "__main__":
    unittest.main()
