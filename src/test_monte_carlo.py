"""Unit tests for monte_carlo.py and the "monte_carlo" method of var_methods.py."""

# รัน: .\.venv\Scripts\python.exe -m unittest discover -s src -v

import unittest

import numpy as np
import pandas as pd

from data_loader import portfolio_log_returns, stocks
from historical_risk import historical_var
from monte_carlo import (monte_carlo_cvar, monte_carlo_var, money_lost, portfolio_cumulative,
                         portfolio_paths, simulate_bootstrap, simulate_normal)
from parametric_var import parametric_var
from sharpe_search import hold
from var_methods import var_by_method


def make_returns(seed=7, days=252):
    """Correlated synthetic daily log returns for the six stocks."""
    rng = np.random.default_rng(seed)
    mean = np.linspace(-0.0005, 0.001, len(stocks))
    vol = np.linspace(0.01, 0.025, len(stocks))
    corr = np.full((len(stocks), len(stocks)), 0.4) + 0.6 * np.eye(len(stocks))
    cov = np.outer(vol, vol) * corr
    data = rng.multivariate_normal(mean, cov, size=days)
    return pd.DataFrame(data, index=pd.bdate_range("2025-11-10", periods=days), columns=stocks)


class Reproducibility(unittest.TestCase):
    """seed เดิม -> ผลเหมือนเดิมทุกหลัก, seed ต่าง -> ผลต่าง"""

    def setUp(self):
        self.returns = make_returns()

    def test_same_seed_identical(self):
        for simulate in (simulate_normal, simulate_bootstrap):
            with self.subTest(simulate=simulate.__name__):
                a = simulate(self.returns, 500, 5, 42)
                b = simulate(self.returns, 500, 5, 42)
                self.assertTrue(np.array_equal(a, b))

    def test_different_seed_differs(self):
        for simulate in (simulate_normal, simulate_bootstrap):
            with self.subTest(simulate=simulate.__name__):
                self.assertFalse(np.array_equal(simulate(self.returns, 200, 3, 1),
                                                simulate(self.returns, 200, 3, 2)))

    def test_var_by_method_monte_carlo_repeatable(self):
        series = self.returns["META"]
        self.assertEqual(var_by_method(series, 0.95, "monte_carlo"), var_by_method(series, 0.95, "monte_carlo"))

    def test_shape(self):
        for simulate in (simulate_normal, simulate_bootstrap):
            with self.subTest(simulate=simulate.__name__):
                self.assertEqual(simulate(self.returns, 300, 4, 0).shape, (300, 4, len(stocks)))


class NormalModel(unittest.TestCase):
    """simulate_normal: mean และ covariance ของผลจำลองใกล้ค่าที่ใส่เข้าไป"""

    @classmethod
    def setUpClass(cls):
        cls.returns = make_returns()
        cls.sim = simulate_normal(cls.returns, 200000, 1, 3)[:, 0, :]

    def test_mean_close_to_input(self):
        sample_mean = self.returns.mean().to_numpy()
        se = self.returns.std(ddof=1).to_numpy() / np.sqrt(len(self.sim))
        self.assertTrue((np.abs(self.sim.mean(axis=0) - sample_mean) < 5 * se).all())

    def test_covariance_close_to_input(self):
        target = np.cov(self.returns.to_numpy(), rowvar=False, ddof=1)
        got = np.cov(self.sim, rowvar=False, ddof=1)
        self.assertTrue(np.allclose(got, target, rtol=0.03, atol=3e-6))

    def test_correlation_kept(self):
        target = np.corrcoef(self.returns.to_numpy(), rowvar=False)
        got = np.corrcoef(self.sim, rowvar=False)
        self.assertLess(np.abs(got - target).max(), 0.01)

    def test_days_independent_and_scale_with_horizon(self):
        sim = simulate_normal(self.returns, 100000, 10, 5)
        total_var = sim.sum(axis=1).var(axis=0, ddof=1)
        daily_var = self.returns.var(ddof=1).to_numpy()
        self.assertTrue(np.allclose(total_var, 10 * daily_var, rtol=0.03))

    def test_needs_two_days(self):
        with self.assertRaises(ValueError):
            simulate_normal(self.returns.iloc[:1], 10, 1, 0)

    def test_missing_days_dropped(self):
        frame = self.returns.copy()
        frame.iloc[5, 2] = np.nan
        a = simulate_normal(frame, 50, 2, 0)
        b = simulate_normal(frame.drop(frame.index[5]), 50, 2, 0)
        self.assertTrue(np.array_equal(a, b))


class Bootstrap(unittest.TestCase):
    """simulate_bootstrap: สุ่มทั้งแถวจากวันจริง"""

    def setUp(self):
        self.returns = make_returns(days=40)

    def test_every_simulated_day_is_a_real_row(self):
        sim = simulate_bootstrap(self.returns, 300, 5, 9).reshape(-1, len(stocks))
        real = {tuple(row) for row in self.returns.to_numpy()}
        self.assertTrue(all(tuple(row) in real for row in sim))

    def test_rows_drawn_with_replacement(self):
        sim = simulate_bootstrap(self.returns, 1, 200, 9)[0]
        self.assertLess(len({tuple(row) for row in sim}), 200)

    def test_bad_sizes_raise(self):
        for n_sims, horizon in ((0, 1), (1, 0), (2.5, 1)):
            with self.subTest(n_sims=n_sims, horizon=horizon), self.assertRaises(ValueError):
                simulate_bootstrap(self.returns, n_sims, horizon, 0)


class PortfolioPaths(unittest.TestCase):
    """portfolio_paths: rebalance ใช้ portfolio_log_returns, buy and hold ตรงกับ sharpe_search.hold"""

    def setUp(self):
        self.sim = simulate_bootstrap(make_returns(), 50, 8, 11)
        self.w = np.array([0.3, 0.05, 0.35, 0.0, 0.0, 0.3])

    def test_rebalance_is_sum_of_daily_portfolio_log_returns(self):
        expected = np.array([portfolio_log_returns(path, self.w).sum() for path in self.sim])
        self.assertTrue(np.allclose(portfolio_paths(self.sim, self.w, True), expected, rtol=0, atol=1e-14))

    def test_not_weighted_sum_of_log_returns(self):
        wrong = (self.sim @ self.w).sum(axis=1)  # สูตรที่ห้ามใช้
        self.assertFalse(np.allclose(portfolio_paths(self.sim, self.w, True), wrong, rtol=0, atol=1e-12))

    def test_buy_and_hold_matches_sharpe_search_hold(self):
        got = portfolio_cumulative(self.sim, self.w, False)
        for i, path in enumerate(self.sim[:10]):
            daily, wealth = hold(pd.DataFrame(path, columns=stocks), self.w)
            self.assertTrue(np.allclose(got[i], np.log(wealth[:, 0]), rtol=0, atol=1e-14))
            self.assertAlmostEqual(got[i, -1], daily.sum(), places=13)

    def test_one_day_hold_equals_rebalance(self):
        one = self.sim[:, :1, :]
        self.assertTrue(np.allclose(portfolio_paths(one, self.w, True), portfolio_paths(one, self.w, False),
                                    rtol=0, atol=1e-15))

    def test_cumulative_last_column_is_paths(self):
        for rebalance in (True, False):
            self.assertTrue(np.array_equal(portfolio_cumulative(self.sim, self.w, rebalance)[:, -1],
                                           portfolio_paths(self.sim, self.w, rebalance)))

    def test_bad_weights_raise(self):
        for w in (np.full(6, 0.2), np.array([1.2, -0.2, 0, 0, 0, 0]), np.full(5, 0.2)):
            with self.subTest(w=w), self.assertRaises(ValueError):
                portfolio_paths(self.sim, w, True)


class VarAndCvar(unittest.TestCase):

    def test_var_matches_historical_var_on_same_values(self):
        values = make_returns()["ASML"]
        for c in (0.95, 0.99):
            self.assertEqual(monte_carlo_var(values.to_numpy(), c), historical_var(values, c))

    def test_hand_computed(self):
        values = [-0.10, -0.05, 0, 0.05, 0.10]
        self.assertAlmostEqual(monte_carlo_var(values, 0.95)[1], 0.09, places=12)
        self.assertAlmostEqual(monte_carlo_var(values, 0.99)[1], 0.098, places=12)
        self.assertAlmostEqual(monte_carlo_cvar(np.arange(-10, 90) / 100, 0.95), 0.08, places=12)

    def test_cvar_not_below_var(self):
        total = portfolio_paths(simulate_normal(make_returns(), 5000, 10, 1), np.full(6, 1 / 6), True)
        for c in (0.95, 0.99):
            self.assertGreaterEqual(monte_carlo_cvar(total, c), monte_carlo_var(total, c)[1])

    def test_money_lost(self):
        self.assertAlmostEqual(money_lost(0.0485, 100000), (1 - np.exp(-0.0485)) * 100000, places=8)

    def test_bad_confidence_raises(self):
        for c in (0, 1, 1.5):
            with self.subTest(c=c), self.assertRaises(ValueError):
                monte_carlo_var([0.1, 0.2], c)
            with self.subTest(method=c), self.assertRaises(ValueError):
                var_by_method(pd.Series([0.01, -0.02, 0.0]), c, "monte_carlo")


class VarMethodsMonteCarlo(unittest.TestCase):
    """var_by_method(..., "monte_carlo") ใกล้ Parametric (สมมติ normal เหมือนกัน)"""

    def test_close_to_parametric(self):
        series = make_returns()["KO"]
        for c in (0.95, 0.99):
            quantile, var = var_by_method(series, c, "monte_carlo")
            self.assertEqual(quantile, -var)
            self.assertLess(abs(var - parametric_var(series, c)[1]), 0.05 * parametric_var(series, c)[1])

    def test_ignores_missing(self):
        series = make_returns()["KO"]
        gappy = series.copy()
        gappy.iloc[[3, 50]] = np.nan
        self.assertEqual(var_by_method(gappy, 0.95, "monte_carlo"),
                         var_by_method(series.drop(series.index[[3, 50]]), 0.95, "monte_carlo"))


if __name__ == "__main__":
    unittest.main()
