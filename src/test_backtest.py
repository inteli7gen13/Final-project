"""Check forecast timing, portfolio selection, missing data and saved outputs."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import (
    equity_and_drawdown, held_returns, load_locked_portfolios, main, make_grid,
    portfolio_backtest, portfolio_returns, rolling_stock_var, run_backtests, split_returns,
)
from data_loader import build_export_table, stocks
from sharpe_search import final_test, hold


def example_returns(days=20):
    rng = np.random.default_rng(64)
    return pd.DataFrame(rng.normal(0.001, 0.015, (days, 6)),
                        index=pd.bdate_range("2025-01-02", periods=days), columns=stocks)


class StockBacktestTests(unittest.TestCase):
    def test_hand_calculated_quantile_and_no_current_or_future_return(self):
        data = example_returns(8)
        data["JNJ"] = [-0.04, -0.02, 0., 0.02, -0.10, 0.5, 0.3, 0.2]
        daily, _ = rolling_stock_var(data, 4, 4)
        first = daily[(daily.Stock == "JNJ") & (daily.Method == "historical")
                      & (daily.Confidence_Pct == 95)].iloc[0]
        # 5th percentile of four values: -0.04 + 0.15 * 0.02 = -0.037.
        self.assertAlmostEqual(first.VaR, 0.037)
        self.assertEqual(first.Breach, 1)
        self.assertEqual(first.History_End, data.index[3])
        data.loc[data.index[4]:, :] = -0.8
        changed, _ = rolling_stock_var(data, 4, 4)
        pd.testing.assert_series_equal(daily.loc[daily.Date == data.index[4], "VaR"],
                                       changed.loc[changed.Date == data.index[4], "VaR"])

    def test_missing_history_does_not_expand_window_or_count_as_no_breach(self):
        data = example_returns(10)
        data.loc[data.index[3], "JNJ"] = np.nan
        daily, summary = rolling_stock_var(data, 5, 3)
        frame = daily[(daily.Stock == "JNJ") & (daily.Method == "historical")
                      & (daily.Confidence_Pct == 95)].reset_index(drop=True)
        self.assertTrue(frame.loc[:1, "VaR"].isna().all())
        self.assertTrue(frame.loc[:1, "Breach"].isna().all())
        self.assertTrue(frame.loc[2:, "VaR"].notna().all())
        self.assertEqual(frame.History_Start.iloc[0], data.index[2])
        row = summary[(summary.Stock == "JNJ") & (summary.Method == "historical")
                      & (summary.Confidence_Pct == 95)].iloc[0]
        self.assertEqual(row.Scored_Days, 3)
        self.assertEqual(row.Skipped_Days, 2)
        self.assertAlmostEqual(row.Expected_Breaches, 0.15)

    def test_missing_actual_is_not_a_non_breach(self):
        data = example_returns(8)
        data.loc[data.index[4], "JNJ"] = np.nan
        daily, _ = rolling_stock_var(data, 4, 3)
        row = daily[(daily.Stock == "JNJ") & (daily.Date == data.index[4])].iloc[0]
        self.assertTrue(pd.notna(row.VaR))
        self.assertTrue(pd.isna(row.Breach))

    def test_equal_threshold_is_not_a_breach_and_signed_var_is_kept(self):
        data = example_returns(8)
        data["JNJ"] = 0.01
        daily, _ = rolling_stock_var(data, 4, 3)
        frame = daily[(daily.Stock == "JNJ") & (daily.Method == "historical")]
        np.testing.assert_allclose(frame.VaR, -0.01)
        self.assertTrue(frame.Breach.eq(0).all())


class PortfolioBacktestTests(unittest.TestCase):
    def test_split_preserves_missing_rows_and_original_boundary(self):
        data = example_returns(10)
        data.loc[data.index[0], "JNJ"] = np.nan
        train, test = split_returns(data, 0.7)
        self.assertEqual(len(train), 7)
        self.assertEqual(test.index[0], data.index[7])
        self.assertTrue(pd.isna(train.JNJ.iloc[0]))

    def test_selection_cannot_see_test_returns(self):
        data = example_returns()
        original = data.copy(deep=True)
        tables, meta = run_backtests(data, lookback=5)
        altered = data.copy()
        altered.iloc[14:] = -0.5
        changed, changed_meta = run_backtests(altered, lookback=5)
        pd.testing.assert_frame_equal(tables["backtest_weights.csv"], changed["backtest_weights.csv"])
        self.assertEqual(meta["selected_train_score"], changed_meta["selected_train_score"])
        pd.testing.assert_frame_equal(data, original)
        self.assertNotEqual(tables["backtest_portfolio_summary.csv"].Total_Return_Pct.iloc[0],
                            changed["backtest_portfolio_summary.csv"].Total_Return_Pct.iloc[0])

    def test_portfolio_ignores_only_zero_weight_missing_stocks(self):
        data = example_returns(4)
        data["JNJ"] = [0.1, -0.1, np.nan, 0.2]
        data["DUK"] = np.nan
        result = portfolio_returns(data, [1, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(result, data.JNJ, equal_nan=True)

    def test_missing_used_stock_makes_portfolio_day_missing(self):
        data = example_returns(3)
        data.loc[data.index[1], "DUK"] = np.nan
        result = portfolio_returns(data, [0.5, 0.5, 0, 0, 0, 0])
        self.assertTrue(pd.isna(result.iloc[1]))
        self.assertTrue(result.drop(data.index[1]).notna().all())

    def test_portfolio_converts_to_simple_before_weighting(self):
        data = example_returns(2)
        data["JNJ"] = np.log(1.10)
        data["DUK"] = np.log(0.90)
        result = portfolio_returns(data, [0.5, 0.5, 0, 0, 0, 0])
        np.testing.assert_allclose(result, 0.0, atol=1e-15)

    def test_compounding_drawdown_and_initial_baseline(self):
        # ใส่ log return ของ +10%, -20%, +10% แล้วทบต้นด้วย exp(cumsum)
        value, dd = equity_and_drawdown(pd.Series(np.log([1.1, 0.8, 1.1])))
        np.testing.assert_allclose(value, [1.1, 0.88, 0.968])
        np.testing.assert_allclose(dd, [0, -0.2, -0.12], atol=1e-12)
        _, dd = equity_and_drawdown(pd.Series(np.log([0.9, 1.1])))
        self.assertAlmostEqual(dd.iloc[0], -0.1)

    def test_missing_equity_path_does_not_resume(self):
        data = example_returns(8)
        data.loc[data.index[5], "JNJ"] = np.nan
        daily, summary = portfolio_backtest(data.iloc[:4], data.iloc[4:],
                                            {"Example": [1, 0, 0, 0, 0, 0]}, 0.02, "historical")
        self.assertTrue(daily.Value_Index.iloc[1:].isna().all())
        self.assertTrue(pd.isna(summary.Total_Return_Pct.iloc[0]))
        self.assertTrue(pd.isna(summary.Max_Drawdown_Pct.iloc[0]))
        self.assertEqual(summary.Missing_Days.iloc[0], 1)
        self.assertTrue(pd.isna(daily.Breach_95.iloc[1]))

    def test_portfolio_var_is_from_train_and_rates_use_valid_test_days(self):
        data = example_returns(8)
        # วันทดสอบแรกใช้ -0.036 (ไม่ใช่ -0.037 พอดีเกณฑ์) เพราะการแปลง log -> simple -> log
        # อาจทำให้ค่าที่เท่าเกณฑ์คลาดเคลื่อนระดับ 1e-17 จนนับเป็น breach
        data["JNJ"] = [-0.04, -0.02, 0, 0.02, -0.036, -0.04, 0.01, np.nan]
        daily, summary = portfolio_backtest(data.iloc[:4], data.iloc[4:],
                                            {"Example": [1, 0, 0, 0, 0, 0]}, 0.02, "historical")
        self.assertAlmostEqual(summary.Train_VaR_95_Pct.iloc[0], 3.7)
        self.assertEqual(summary.Breaches_95.iloc[0], 1)
        self.assertAlmostEqual(summary.Breach_Rate_95_Pct.iloc[0], 100 / 3)
        self.assertAlmostEqual(summary.Expected_Breaches_95.iloc[0], 0.15)
        self.assertEqual(daily.VaR_95_Pct.nunique(), 1)


LOCKED_CSV = (
    "Validation_Rank,Group,JNJ,DUK,KO,WM,WMT,KHC\n"
    "1,JNJ+DUK+KO+WMT,5,28,32,0,35,0\n"
    "2,DUK+KO+WM+WMT,0,7,31,27,35,0\n"
)


class LockedPortfolioTests(unittest.TestCase):
    def locked(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "locked.csv"
            path.write_text(LOCKED_CSV, encoding="utf-8")
            return load_locked_portfolios(path)

    def test_loads_percent_weights_with_own_equal_weight_benchmark(self):
        locked = self.locked()
        self.assertEqual(list(locked), ["Sharpe_Rank1", "Equal_4_Rank1", "Sharpe_Rank2", "Equal_4_Rank2"])
        np.testing.assert_allclose(locked["Sharpe_Rank1"], [.05, .28, .32, 0, .35, 0])
        np.testing.assert_allclose(locked["Equal_4_Rank2"], [0, .25, .25, .25, .25, 0])

    def test_buy_and_hold_matches_sharpe_search(self):
        data = example_returns(30)
        weights = np.array([.05, .28, .32, 0, .35, 0])
        group = ["JNJ", "DUK", "KO", "WMT"]
        expected, _ = hold(data[group], weights[weights > 0])
        np.testing.assert_allclose(held_returns(data, weights), expected[:, 0], atol=1e-14)
        self.assertFalse(np.allclose(held_returns(data, weights), portfolio_returns(data, weights)))

    def test_locked_mode_reproduces_final_test_and_does_not_reselect(self):
        data = example_returns(40)
        locked = self.locked()
        tables, meta = run_backtests(data, lookback=5, locked=locked)
        self.assertEqual(meta["holding"], "buy_and_hold")
        self.assertNotIn("candidates", meta)
        summary = tables["backtest_portfolio_summary.csv"].set_index("Portfolio")
        self.assertEqual(list(summary.index), list(locked) + ["Equal_6"])
        test = data.iloc[28:]
        selected = {"Group": "JNJ+DUK+KO+WMT", "JNJ": 5, "DUK": 28, "KO": 32, "WMT": 35}
        reference, _ = final_test(test, selected, 1.0)
        reference = reference.set_index("Portfolio")
        for ours, theirs in (("Sharpe_Rank1", "Selected"), ("Equal_4_Rank1", "Equal_4")):
            self.assertAlmostEqual(summary.loc[ours, "Total_Return_Pct"],
                                   reference.loc[theirs, "Cumulative_Return_Pct"], places=10)
            self.assertAlmostEqual(summary.loc[ours, "Daily_Sharpe"],
                                   reference.loc[theirs, "Daily_Sharpe"], places=10)

    def test_cli_locked_mode_checks_sibling_splits_file(self):
        with tempfile.TemporaryDirectory() as folder:
            out_dir = Path(folder)
            source, locked = out_dir / "input.csv", out_dir / "locked.csv"
            data = example_returns(40)
            build_export_table(data).to_csv(source)
            locked.write_text(LOCKED_CSV, encoding="utf-8")
            (out_dir / "sharpe_splits.csv").write_text(
                f"Split,Start,End,Days\nFinal Test,{data.index[28].date()},{data.index[-1].date()},12\n")
            with contextlib.redirect_stdout(io.StringIO()):
                main(["--returns", str(source), "--out-dir", str(out_dir), "--lookback", "5",
                      "--portfolio-file", str(locked)])
            meta = json.loads((out_dir / "backtest_run.json").read_text())
            self.assertTrue(meta["final_test_start_checked"])
            self.assertEqual(meta["holding"], "buy_and_hold")

    def test_mismatched_final_test_start_fails(self):
        with self.assertRaises(ValueError):
            run_backtests(example_returns(40), lookback=5, locked=self.locked(),
                          expected_test_start="2025-01-03")


class BacktestValidationAndExportTests(unittest.TestCase):
    def test_invalid_settings_fail_clearly(self):
        for settings in ({"train_ratio": 1}, {"lookback": 15}, {"step": 0.3},
                         {"min_weight": 0.13}, {"max_weight": 0.2}, {"rf": np.nan}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                run_backtests(example_returns(), **({"lookback": 5} | settings))
        for mutate in (lambda d: d.iloc[::-1], lambda d: pd.concat([d, d.iloc[-1:]])):
            with self.assertRaises(ValueError):
                split_returns(mutate(example_returns()), 0.7)

    def test_original_fifteen_groups_and_660_candidates(self):
        grid = make_grid(0.1, 0.1, 0.4)
        self.assertEqual(len(grid), 44)
        tables, meta = run_backtests(example_returns(), lookback=5)
        self.assertEqual(meta["groups"], 15)
        self.assertEqual(meta["candidates"], 660)
        self.assertEqual((tables["backtest_weights.csv"].Selected_Weight_Pct > 0).sum(), 4)

    def test_cli_exports_readable_numeric_csv_json_and_png(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as folder:
            out_dir = Path(folder)
            source = out_dir / "input.csv"
            build_export_table(example_returns()).to_csv(source)
            with contextlib.redirect_stdout(io.StringIO()):
                main(["--returns", str(source), "--out-dir", str(out_dir), "--lookback", "5"])
            stock = pd.read_csv(out_dir / "backtest_stock_summary.csv")
            daily = pd.read_csv(out_dir / "backtest_stock_daily.csv")
            self.assertEqual(len(stock), 24)
            self.assertTrue(stock.Scored_Days.eq(6).all())
            np.testing.assert_allclose(daily.Return_Pct, daily.Return * 100, atol=1e-8)
            np.testing.assert_allclose(daily.VaR_Pct, daily.VaR * 100, atol=1e-8)
            self.assertTrue((pd.to_datetime(daily.History_End) < pd.to_datetime(daily.Date)).all())
            self.assertEqual(len(json.loads((out_dir / "backtest_run.json").read_text())["input_sha256"]), 64)
            for filename in ("backtest_portfolio.png", "backtest_stock_var.png"):
                with Image.open(out_dir / filename) as image:
                    image.verify()

    def test_spy_benchmark_included_in_summary_and_chart(self):
        from PIL import Image
        data = example_returns(40)
        spy = pd.Series(0.001, index=data.index, name="SPY")
        spy.iloc[-1] = np.nan  # trailing missing last day (like Investing.com SPY ending 1 day early)
        tables, meta = run_backtests(data, lookback=5, locked=LockedPortfolioTests().locked(),
                                     benchmarks={"SPY": spy})
        summary = tables["backtest_portfolio_summary.csv"].set_index("Portfolio")
        self.assertIn("SPY", summary.index)
        self.assertEqual(summary.loc["SPY", "Valid_Days"], 11)
        self.assertEqual(summary.loc["SPY", "Missing_Days"], 1)
        self.assertAlmostEqual(summary.loc["SPY", "Total_Return_Pct"], np.expm1(0.011) * 100, places=8)
        with tempfile.TemporaryDirectory() as folder:
            out_dir = Path(folder)
            from backtest import save_plots
            save_plots(tables, meta, out_dir)
            with Image.open(out_dir / "backtest_portfolio.png") as image:
                image.verify()


if __name__ == "__main__":
    unittest.main()
