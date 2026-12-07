"""Unit tests for parametric_var.py and var_methods.py (standard library unittest)."""

# ชุดทดสอบ Parametric VaR และตัวรวมวิธี VaR (var_methods.py)
# รันจากโฟลเดอร์โปรเจกต์: py src/test_parametric_var.py
# หรือ py -m unittest discover -s src -v
# ใช้เฉพาะ unittest ของ Python ไม่ต้องติดตั้งอะไรเพิ่ม

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import DATA_DIR, groups, portfolio_log_returns, stocks
from export_dashboard_data import search
from grid_search import portfolio_metrics, weight_grid
from historical_risk import historical_var, load_daily_returns
from parametric_var import build_readable_summary, parametric_var, summarize_parametric_var
from var_methods import METHODS, compare_var, var_by_method

# ค่าอ้างอิงที่คำนวณมือ (อิสระจากโค้ดที่ทดสอบ)
Z95 = 1.6448536269514715   # inv_cdf(0.95)
Z99 = 2.3263478740408408   # inv_cdf(0.99)
SD5 = 0.015811388300841896  # std (ddof=1) ของ [-.02,-.01,0,.01,.02] = sqrt(0.001/4)
SYMMETRIC = [-0.02, -0.01, 0.0, 0.01, 0.02]  # ค่าเฉลี่ย 0
SHIFTED = [0.01, 0.03, 0.02, 0.04, 0.0]      # ค่าเฉลี่ย 0.02 ส่วนเบี่ยงเบนเท่าเดิม


def make_returns(seed=0, days=252, nan_stock=None):
    """Synthetic daily returns for all six stocks, optional missing values in one stock."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2025-11-10", periods=days)
    data = {s: rng.normal(0.0005, 0.01 + 0.004 * i, days) for i, s in enumerate(stocks)}
    frame = pd.DataFrame(data, index=index)
    if nan_stock:
        frame.loc[frame.index[[3, 40, 100]], nan_stock] = np.nan
    return frame


class ParametricVarFormula(unittest.TestCase):
    """สูตร VaR = -(mean - z x std) ต้องตรงกับที่คำนวณมือ"""

    def test_hand_computed_zero_mean_95(self):
        quantile, var = parametric_var(pd.Series(SYMMETRIC), 0.95)
        self.assertAlmostEqual(var, Z95 * SD5, places=12)
        self.assertAlmostEqual(var, 0.026007419393777858, places=12)

    def test_hand_computed_zero_mean_99(self):
        _, var = parametric_var(pd.Series(SYMMETRIC), 0.99)
        self.assertAlmostEqual(var, 0.036782789559297764, places=12)

    def test_hand_computed_with_mean(self):
        _, var95 = parametric_var(pd.Series(SHIFTED), 0.95)
        _, var99 = parametric_var(pd.Series(SHIFTED), 0.99)
        self.assertAlmostEqual(var95, 0.0060074193937778575, places=12)
        self.assertAlmostEqual(var99, 0.016782789559297764, places=12)

    def test_quantile_is_negative_of_var(self):
        quantile, var = parametric_var(pd.Series(SHIFTED), 0.95)
        self.assertAlmostEqual(quantile, -var, places=15)

    def test_uses_sample_std_ddof1(self):
        # ถ้าใช้ ddof=0 ค่าจะเป็น sqrt(0.001/5) ซึ่งต่างจาก SD5 ชัดเจน
        _, var = parametric_var(pd.Series(SYMMETRIC), 0.95)
        population_sd = math.sqrt(0.001 / 5)
        self.assertGreater(abs(var - Z95 * population_sd), 1e-4)

    def test_z_values_at_95_and_99(self):
        from statistics import NormalDist
        self.assertAlmostEqual(NormalDist().inv_cdf(0.95), 1.6449, places=4)
        self.assertAlmostEqual(NormalDist().inv_cdf(0.99), 2.3263, places=4)

    def test_var_99_not_less_than_var_95(self):
        values = pd.Series(make_returns()["ASML"])
        self.assertGreaterEqual(parametric_var(values, 0.99)[1], parametric_var(values, 0.95)[1])

    def test_higher_confidence_gives_higher_var_for_many_levels(self):
        values = make_returns()["KO"]
        levels = [0.80, 0.90, 0.95, 0.975, 0.99, 0.999]
        results = [parametric_var(values, c)[1] for c in levels]
        self.assertEqual(results, sorted(results))

    def test_scaling_returns_scales_var(self):
        _, base = parametric_var(pd.Series(SYMMETRIC), 0.95)
        _, doubled = parametric_var(pd.Series([2 * r for r in SYMMETRIC]), 0.95)
        self.assertAlmostEqual(doubled, 2 * base, places=12)

    def test_zero_volatility_gives_minus_mean(self):
        # return คงที่ std = 0 -> VaR = -mean (ไม่ error)
        _, var = parametric_var(pd.Series([0.01] * 10), 0.95)
        self.assertAlmostEqual(var, -0.01, places=15)

    def test_var_can_be_negative_when_threshold_is_a_gain(self):
        # คงเครื่องหมายเหมือน historical_var: VaR ติดลบ = ขีดขาดทุนที่ 5% ยังเป็นกำไร
        _, var = parametric_var(pd.Series([0.05, 0.051, 0.049, 0.05, 0.05]), 0.95)
        self.assertLess(var, 0)

    def test_returns_python_floats(self):
        quantile, var = parametric_var(pd.Series(SYMMETRIC), 0.95)
        self.assertIsInstance(quantile, float)
        self.assertIsInstance(var, float)


class ParametricVarInputs(unittest.TestCase):
    """ข้อมูลที่หาย ผิดปกติ หรือไม่พอ ต้องจัดการถูกต้อง"""

    def test_missing_values_are_ignored(self):
        clean = pd.Series(SYMMETRIC)
        with_nan = pd.Series([np.nan] + SYMMETRIC[:2] + [np.nan] + SYMMETRIC[2:])
        self.assertAlmostEqual(parametric_var(clean, 0.95)[1], parametric_var(with_nan, 0.95)[1], places=15)

    def test_input_is_not_modified(self):
        series = pd.Series([np.nan] + SYMMETRIC)
        before = series.copy()
        parametric_var(series, 0.95)
        pd.testing.assert_series_equal(series, before)

    def test_index_and_order_do_not_matter(self):
        a = pd.Series(SYMMETRIC, index=pd.bdate_range("2026-01-01", periods=5))
        b = pd.Series(SYMMETRIC[::-1], index=pd.bdate_range("2025-01-01", periods=5))
        self.assertAlmostEqual(parametric_var(a, 0.95)[1], parametric_var(b, 0.95)[1], places=15)

    def test_empty_series_raises(self):
        with self.assertRaises(ValueError):
            parametric_var(pd.Series([], dtype=float), 0.95)

    def test_single_value_raises(self):
        with self.assertRaisesRegex(ValueError, "at least two"):
            parametric_var(pd.Series([0.01]), 0.95)

    def test_all_missing_raises(self):
        with self.assertRaises(ValueError):
            parametric_var(pd.Series([np.nan, np.nan, np.nan]), 0.95)

    def test_exactly_two_values_work(self):
        _, var = parametric_var(pd.Series([-0.01, 0.01]), 0.95)
        self.assertTrue(math.isfinite(var))

    def test_invalid_confidence_raises(self):
        for bad in (0, 1, 1.5, -0.1, 95):
            with self.subTest(confidence=bad):
                # ต้องเป็นข้อความ error ของเราเอง (ระบุคำว่า Confidence) ไม่ใช่ error ภายในของไลบรารี
                with self.assertRaisesRegex(ValueError, "Confidence"):
                    parametric_var(pd.Series(SYMMETRIC), bad)

    def test_log_return_below_minus_one_is_allowed(self):
        # log return ไม่มีขอบล่าง: -1.5 = ราคาเหลือ e^-1.5 ไม่ใช่ขาดทุนเกิน 100%
        values = [0.01, -1.5, 0.02]
        _, var = parametric_var(pd.Series(values), 0.95)
        expected = -(np.mean(values) - Z95 * np.std(values, ddof=1))
        self.assertAlmostEqual(var, expected, places=12)

    def test_infinite_return_raises(self):
        with self.assertRaises(ValueError):
            parametric_var(pd.Series([0.01, np.inf, 0.02]), 0.95)

    def test_return_of_exactly_minus_one_is_allowed(self):
        _, var = parametric_var(pd.Series([-1.0, 0.0, 0.01]), 0.95)
        self.assertTrue(math.isfinite(var))


class ParametricSummary(unittest.TestCase):
    """ตารางสรุปรายหุ้น (parametric_var.csv)"""

    def setUp(self):
        self.returns = make_returns(nan_stock="KHC")
        self.summary = summarize_parametric_var(self.returns)

    def test_row_count_is_stocks_times_levels(self):
        self.assertEqual(len(self.summary), len(stocks) * 2)

    def test_pct_columns_are_100_times_decimals(self):
        self.assertTrue(np.allclose(self.summary["VaR_Pct"], self.summary["VaR"] * 100))
        self.assertTrue(np.allclose(self.summary["Confidence_Pct"], self.summary["Confidence"] * 100))

    def test_missing_values_excluded_per_stock(self):
        counts = self.summary.drop_duplicates("Stock").set_index("Stock")["Observations"]
        self.assertEqual(counts["KHC"], len(self.returns) - 3)
        self.assertEqual(counts["ASML"], len(self.returns))

    def test_mean_and_std_match_numpy(self):
        row = self.summary[(self.summary["Stock"] == "KO") & (self.summary["Confidence"] == 0.95)].iloc[0]
        values = self.returns["KO"].dropna().to_numpy()
        self.assertAlmostEqual(row["Mean"], values.mean(), places=12)
        self.assertAlmostEqual(row["Std"], values.std(ddof=1), places=12)

    def test_var_equals_function_result(self):
        for stock in stocks:
            row = self.summary[(self.summary["Stock"] == stock) & (self.summary["Confidence"] == 0.99)].iloc[0]
            expected = parametric_var(self.returns[stock].dropna(), 0.99)[1]
            self.assertAlmostEqual(row["VaR"], expected, places=15)

    def test_readable_summary_layout(self):
        readable = build_readable_summary(self.summary)
        self.assertEqual(list(readable["Stock"]), stocks)
        for column in ("ParamVaR_95_Pct", "ParamVaR_99_Pct", "Observations", "Mean", "Std"):
            self.assertIn(column, readable.columns)
        self.assertTrue((readable["ParamVaR_99_Pct"] >= readable["ParamVaR_95_Pct"]).all())

    def test_custom_confidence_levels(self):
        summary = summarize_parametric_var(self.returns, (0.90, 0.975))
        self.assertEqual(sorted(summary["Confidence"].unique()), [0.90, 0.975])


class VarMethods(unittest.TestCase):
    """var_by_method: historical / parametric / average / max"""

    def setUp(self):
        self.values = make_returns()["META"]

    def test_historical_matches_historical_var(self):
        self.assertEqual(var_by_method(self.values, 0.95, "historical"), historical_var(self.values, 0.95))

    def test_parametric_matches_parametric_var(self):
        self.assertEqual(var_by_method(self.values, 0.99, "parametric"), parametric_var(self.values, 0.99))

    def test_average_is_mean_of_both(self):
        hist = historical_var(self.values, 0.95)[1]
        param = parametric_var(self.values, 0.95)[1]
        self.assertAlmostEqual(var_by_method(self.values, 0.95, "average")[1], (hist + param) / 2, places=15)

    def test_max_is_larger_of_both(self):
        hist = historical_var(self.values, 0.99)[1]
        param = parametric_var(self.values, 0.99)[1]
        self.assertEqual(var_by_method(self.values, 0.99, "max")[1], max(hist, param))

    def test_max_not_below_other_methods(self):
        for confidence in (0.95, 0.99):
            top = var_by_method(self.values, confidence, "max")[1]
            for method in ("historical", "parametric", "average"):
                self.assertGreaterEqual(top, var_by_method(self.values, confidence, method)[1])

    def test_average_between_the_two(self):
        hist = historical_var(self.values, 0.99)[1]
        param = parametric_var(self.values, 0.99)[1]
        avg = var_by_method(self.values, 0.99, "average")[1]
        self.assertGreaterEqual(avg, min(hist, param))
        self.assertLessEqual(avg, max(hist, param))

    def test_quantile_is_negative_var_for_every_method(self):
        for method in METHODS:
            with self.subTest(method=method):
                quantile, var = var_by_method(self.values, 0.95, method)
                self.assertAlmostEqual(quantile, -var, places=15)

    def test_default_method_is_historical(self):
        self.assertEqual(var_by_method(self.values, 0.95), historical_var(self.values, 0.95))

    def test_unknown_method_raises(self):
        with self.assertRaises(ValueError):
            var_by_method(self.values, 0.95, "no_such_method")

    def test_methods_list(self):
        self.assertEqual(set(METHODS), {"historical", "parametric", "average", "max", "monte_carlo"})

    def test_compare_table_diff_and_combined(self):
        table = compare_var(make_returns(), "max").set_index("Stock")
        self.assertEqual(list(table.index), stocks)
        self.assertTrue(np.allclose(table["Diff_95"], table["Hist_95"] - table["Param_95"]))
        self.assertTrue(np.allclose(table["Combined_99"], np.maximum(table["Hist_99"], table["Param_99"])))


class GridSearchConsistency(unittest.TestCase):
    """VaR ใน grid search (แบบเวกเตอร์) ต้องตรงกับฟังก์ชัน VaR ทีละพอร์ต"""

    @classmethod
    def setUpClass(cls):
        cls.returns = make_returns()

    def test_weight_grid_sums_to_one_and_respects_limits(self):
        grid = weight_grid(4, 10, 1, 4)
        self.assertTrue(np.allclose(grid.sum(axis=1), 1.0))
        self.assertTrue((grid >= 0.1 - 1e-12).all() and (grid <= 0.4 + 1e-12).all())

    def test_vectorized_search_matches_scalar_var(self):
        grid = weight_grid(4, 10, 1, 4)
        for method in METHODS:
            for confidence in (0.95, 0.99):
                with self.subTest(method=method, confidence=confidence):
                    results = search(self.returns, grid, 0.02, confidence, method)
                    first_group = results[results["Group"] == "+".join(self.group_names())]
                    for position in (0, len(grid) // 2, len(grid) - 1):
                        weights = grid[position]
                        port = pd.Series(portfolio_log_returns(self.returns[self.group_names()].to_numpy(), weights))
                        expected = var_by_method(port, confidence, method)[1]
                        self.assertAlmostEqual(first_group.iloc[position]["VaR"], expected, places=12)

    def test_portfolio_metrics_var_matches_function(self):
        port = portfolio_log_returns(self.returns[stocks], np.full(len(stocks), 1 / len(stocks)))
        for method in METHODS:
            with self.subTest(method=method):
                metrics = portfolio_metrics(port, 0.02, method, 0.99)
                self.assertAlmostEqual(metrics["VaR"], var_by_method(port, 0.99, method)[1], places=15)
                self.assertAlmostEqual(metrics["VaR95"], var_by_method(port, 0.95, method)[1], places=15)

    @staticmethod
    def group_names():
        return list(groups[0])


class RealDataRegression(unittest.TestCase):
    """เทียบกับผลจริงที่รันบนข้อมูลของโปรเจกต์ (ข้ามอัตโนมัติถ้าข้อมูลเป็นคนละชุด)"""

    # ผลของ parametric_var.py บน daily_returns.csv (log return) ช่วง 2025-11-10 ถึง 2026-11-10 (252 แถว)
    # ค่าเดิมแบบ simple return: ASML (4.8309, 6.9176), META (4.2581, 6.0420), KO (1.8091, 2.6180),
    # CVX (2.3966, 3.4518), WMB (2.6583, 3.7908), KHC (2.8608, 4.0630)
    EXPECTED = {
        "ASML": (4.8766, 6.9628), "META": (4.2703, 6.0453), "KO": (1.8075, 2.6129),
        "CVX": (2.4109, 3.4669), "WMB": (2.6794, 3.8149), "KHC": (2.8733, 4.0744),
    }

    def test_matches_recorded_results(self):
        path = DATA_DIR / "daily_returns.csv"
        if not path.exists():
            self.skipTest("daily_returns.csv not found")
        returns = load_daily_returns(path)
        if not (len(returns) == 252 and returns.index[0] == pd.Timestamp("2025-11-10")
                and returns.index[-1] == pd.Timestamp("2026-11-10")):
            self.skipTest("daily_returns.csv is a different sample than the recorded run")
        for stock, (var95, var99) in self.EXPECTED.items():
            observed = returns[stock].dropna()
            self.assertAlmostEqual(parametric_var(observed, 0.95)[1] * 100, var95, delta=6e-5)
            self.assertAlmostEqual(parametric_var(observed, 0.99)[1] * 100, var99, delta=6e-5)

    def test_csv_loader_round_trip(self):
        # อ่านไฟล์ที่เขียนเองแล้ว parametric ต้องได้ค่าเดียวกับคำนวณจากตารางตรง ๆ
        frame = make_returns()
        table = pd.DataFrame({"Date": frame.index.strftime("%Y-%m-%d")})
        for s in stocks:
            table[f"{s}_Return"] = frame[s].to_numpy()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "daily_returns.csv"
            table.to_csv(path, index=False)
            loaded = load_daily_returns(path)
        for s in stocks:
            self.assertAlmostEqual(parametric_var(loaded[s], 0.95)[1], parametric_var(frame[s], 0.95)[1], places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
