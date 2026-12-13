import unittest

import numpy as np
import pandas as pd

from data_loader import (
    build_export_table, calculate_daily_returns, find_missing_prices, groups,
    growth_from_log, log_to_simple, portfolio_log_returns, select_market_window,
    simple_to_log, stocks, validate_prices,
)

LN_102 = np.log(1.02)  # 100 -> 102 คือ log return ln(1.02) ไม่ใช่ 0.02


class DailyReturnsTests(unittest.TestCase):
    def setUp(self):
        self.prices = pd.DataFrame(
            {stock: [100.0, 102.0, 101.0, 103.0] for stock in stocks},
            index=pd.to_datetime(["2026-11-05", "2026-11-06", "2026-11-09", "2026-11-10"]),
        )

    def test_formula_first_day_and_trading_calendar_gap(self):
        result = calculate_daily_returns(self.prices)
        self.assertEqual(result.columns.tolist(), stocks)
        self.assertEqual(result.index.name, "Date")
        self.assertTrue(result.iloc[0].isna().all())
        for stock in stocks:
            self.assertAlmostEqual(result[stock].iloc[1], LN_102, places=15)
            self.assertNotAlmostEqual(result[stock].iloc[1], 0.02, places=6)
            self.assertAlmostEqual(result[stock].iloc[2], np.log(101 / 102))
            self.assertAlmostEqual(result[stock].iloc[3], np.log(103 / 101))

    def test_log_returns_add_across_time(self):
        result = calculate_daily_returns(self.prices)
        for stock in stocks:
            self.assertAlmostEqual(result[stock].iloc[1:].sum(), np.log(103 / 100), places=14)
        growth = growth_from_log(result["JNJ"].iloc[1:])
        np.testing.assert_allclose(growth, [1.02, 1.01, 1.03])

    def test_missing_price_invalidates_both_adjacent_returns(self):
        self.prices.loc[self.prices.index[1], "JNJ"] = np.nan
        result = calculate_daily_returns(self.prices)
        self.assertTrue(result["JNJ"].iloc[:3].isna().all())
        self.assertAlmostEqual(result["JNJ"].iloc[3], np.log(103 / 101))
        self.assertAlmostEqual(result["DUK"].iloc[1], LN_102)
        report = find_missing_prices(validate_prices(self.prices))
        self.assertEqual(report.to_dict("records"), [
            {"Date": pd.Timestamp("2026-11-06"), "Stock": "JNJ"},
        ])

    def test_all_missing_day_is_preserved(self):
        self.prices.iloc[1] = np.nan
        result = calculate_daily_returns(self.prices)
        self.assertEqual(len(result), 4)
        self.assertTrue(result.iloc[1:3].isna().all().all())
        self.assertEqual(len(find_missing_prices(validate_prices(self.prices))), 6)

    def test_missing_first_last_consecutive_and_entire_stock(self):
        for values in ([np.nan, 102, 101, 103], [100, 102, 101, np.nan],
                       [100, np.nan, np.nan, 103], [np.nan] * 4):
            with self.subTest(values=values):
                self.prices["JNJ"] = values
                result = calculate_daily_returns(self.prices)
                for i in range(1, 4):
                    if pd.isna(values[i]) or pd.isna(values[i - 1]):
                        self.assertTrue(pd.isna(result["JNJ"].iloc[i]))
                    else:
                        self.assertAlmostEqual(result["JNJ"].iloc[i], np.log(values[i] / values[i - 1]))

    def test_missing_stock_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing stock columns: KHC"):
            calculate_daily_returns(self.prices.drop(columns="KHC"))

    def test_invalid_prices_report_stock_and_date(self):
        for value in (0, -1, np.inf, -np.inf, "bad", True):
            with self.subTest(value=value):
                data = self.prices.astype(object)
                data.iloc[1, 0] = value
                with self.assertRaisesRegex(ValueError, "JNJ on 2026-11-06"):
                    calculate_daily_returns(data)

    def test_invalid_dates_rejected(self):
        for index, message in (
            (self.prices.index[::-1], "ascending"),
            (["2026-11-05", "2026-11-05", "2026-11-09", "2026-11-10"], "Duplicate"),
            (["2026-11-05", "bad", "2026-11-09", "2026-11-10"], "Invalid"),
            (range(4), "date index"),
        ):
            with self.subTest(index=index):
                data = self.prices.copy()
                data.index = index
                with self.assertRaisesRegex(ValueError, message):
                    calculate_daily_returns(data)

    def test_empty_and_duplicate_columns_rejected(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            calculate_daily_returns(self.prices.iloc[:0])
        data = pd.concat([self.prices, self.prices[["JNJ"]]], axis=1)
        with self.assertRaisesRegex(ValueError, "Duplicate price columns"):
            calculate_daily_returns(data)

    def test_single_observation(self):
        self.assertTrue(calculate_daily_returns(self.prices.iloc[:1]).isna().all().all())

    def test_yfinance_adjusted_close_preferred_and_close_fallback(self):
        adjusted = self.prices.copy()
        adjusted.iloc[1] = 110
        data = pd.concat({"Close": self.prices, "Adj Close": adjusted}, axis=1)
        for frame in (data, data.swaplevel(axis=1)):
            with self.subTest(columns=frame.columns):
                result = calculate_daily_returns(frame)
                self.assertAlmostEqual(result["JNJ"].iloc[1], np.log(1.1))
        close_only = pd.concat({"Close": self.prices}, axis=1)
        self.assertAlmostEqual(calculate_daily_returns(close_only)["JNJ"].iloc[1], LN_102)

    def test_adjusted_missing_price_does_not_fall_back_to_close(self):
        adjusted = self.prices.copy()
        adjusted.iloc[1, 0] = np.nan
        data = pd.concat({"Close": self.prices, "Adj Close": adjusted}, axis=1)
        self.assertTrue(calculate_daily_returns(data)["JNJ"].iloc[1:3].isna().all())

    def test_date_column_and_original_groups(self):
        data = self.prices.rename_axis("Date").reset_index()
        result = calculate_daily_returns(data)
        self.assertAlmostEqual(result["JNJ"].iloc[1], LN_102)
        self.assertEqual(len(groups), 15)
        self.assertEqual(groups[0], ("JNJ", "DUK", "KO", "WM"))
        self.assertTrue(all(len(group) == 4 for group in groups))
        pd.testing.assert_frame_equal(data, self.prices.rename_axis("Date").reset_index())

    def test_export_contains_both_numeric_units(self):
        result = build_export_table(calculate_daily_returns(self.prices))
        self.assertEqual(result.shape, (4, 12))
        for stock in stocks:
            self.assertAlmostEqual(result[f"{stock}_Return"].iloc[1], LN_102)
            self.assertAlmostEqual(result[f"{stock}_Return_Pct"].iloc[1], LN_102 * 100)
            self.assertTrue(pd.api.types.is_numeric_dtype(result[f"{stock}_Return_Pct"]))
            self.assertTrue(pd.isna(result[f"{stock}_Return_Pct"].iloc[0]))

    def test_live_window_includes_baseline_and_missing_whole_session(self):
        import exchange_calendars as xcals

        calendar = xcals.get_calendar("XNYS", start="2025-10-20", end="2026-11-10")
        sessions = calendar.sessions_in_range("2025-10-20", "2026-11-10")
        prices = pd.DataFrame(100.0, index=sessions, columns=stocks)
        prices.loc["2025-11-10"] = 102.0
        prices = prices.drop(pd.Timestamp("2026-01-05"))
        selected, missing = select_market_window(prices, calendar, sessions, years=1)
        self.assertEqual(selected.index[0], pd.Timestamp("2025-11-07"))
        result = calculate_daily_returns(selected).iloc[1:]
        self.assertEqual(result.index[0], pd.Timestamp("2025-11-10"))
        self.assertEqual(result.index[-1], pd.Timestamp("2026-11-10"))
        np.testing.assert_allclose(result.iloc[0], LN_102)
        self.assertTrue(result.loc["2026-01-05":"2026-01-06"].isna().all().all())
        self.assertEqual(len(missing), 6)
        self.assertEqual(set(missing["Stock"]), set(stocks))

    def test_latest_incomplete_session_is_reported_and_excluded(self):
        import exchange_calendars as xcals

        calendar = xcals.get_calendar("XNYS", start="2025-10-20", end="2026-11-10")
        sessions = calendar.sessions_in_range("2025-10-20", "2026-11-10")
        prices = pd.DataFrame(100.0, index=sessions, columns=stocks)
        prices.loc["2026-11-10", "KHC"] = np.nan
        selected, missing = select_market_window(prices, calendar, sessions, years=1)
        self.assertEqual(selected.index[-1], pd.Timestamp("2026-11-09"))
        self.assertEqual(missing.to_dict("records"), [
            {"Date": pd.Timestamp("2026-11-10"), "Stock": "KHC"},
        ])


class LogReturnHelperTests(unittest.TestCase):
    def test_simple_log_round_trip(self):
        simple = np.array([-0.5, -0.1, 0.0, 0.02, 1.0])
        np.testing.assert_allclose(simple_to_log(simple), np.log(1 + simple))
        np.testing.assert_allclose(log_to_simple(simple_to_log(simple)), simple, atol=1e-15)

    def test_half_half_plus_ten_minus_ten_is_zero(self):
        logs = simple_to_log(np.array([[0.10, -0.10]]))
        self.assertAlmostEqual(portfolio_log_returns(logs, [0.5, 0.5])[0], 0.0, places=15)
        # การถ่วงน้ำหนัก log ตรง ๆ จะได้ค่าลบ ซึ่งผิด
        self.assertLess(logs[0] @ [0.5, 0.5], -0.005)

    def test_vector_and_matrix_weights(self):
        frame = pd.DataFrame(simple_to_log(np.array([[0.10, -0.05], [0.02, 0.04]])),
                             index=pd.bdate_range("2026-01-05", periods=2), columns=["A", "B"])
        vector = portfolio_log_returns(frame, [0.25, 0.75])
        self.assertIsInstance(vector, pd.Series)
        self.assertTrue(vector.index.equals(frame.index))
        np.testing.assert_allclose(vector, np.log1p([0.25 * 0.10 + 0.75 * -0.05, 0.25 * 0.02 + 0.75 * 0.04]))
        weights = np.array([[1.0, 0.0], [0.25, 0.75], [0.0, 1.0]])
        matrix = portfolio_log_returns(frame.to_numpy(), weights)
        self.assertEqual(matrix.shape, (2, 3))
        np.testing.assert_allclose(matrix[:, 1], vector)
        np.testing.assert_allclose(matrix[:, 0], frame["A"])
        np.testing.assert_allclose(matrix[:, 2], frame["B"])
        with self.assertRaises(ValueError):
            portfolio_log_returns(frame, [1.0])

    def test_missing_used_stock_gives_nan(self):
        result = portfolio_log_returns(np.array([[np.nan, 0.01]]), [0.5, 0.5])
        self.assertTrue(np.isnan(result[0]))

    def test_missing_unused_stock_is_ignored(self):
        frame = pd.DataFrame(
            [[np.nan, 0.01], [0.02, -0.01]],
            index=pd.bdate_range("2026-01-05", periods=2),
            columns=["A", "B"],
        )
        vector = portfolio_log_returns(frame, [0.0, 1.0])
        np.testing.assert_allclose(vector, [0.01, -0.01], atol=1e-15)
        weights = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]])
        matrix = portfolio_log_returns(frame, weights)
        self.assertAlmostEqual(matrix.iloc[0, 0], 0.01, places=15)
        self.assertTrue(np.isnan(matrix.iloc[0, 1]))
        self.assertTrue(np.isnan(matrix.iloc[0, 2]))
        self.assertTrue(matrix.iloc[1].notna().all())

    def test_invalid_weights_rejected(self):
        logs = np.array([[0.01, 0.02]])
        for bad in ([-0.2, 1.2], [0.5, 0.4], [np.nan, 1.0], [np.inf, 0.0]):
            with self.subTest(weights=bad), self.assertRaises(ValueError):
                portfolio_log_returns(logs, bad)

    def test_growth_from_log(self):
        logs = pd.Series(np.log([1.1, 0.8, 1.1]))
        np.testing.assert_allclose(growth_from_log(logs), [1.1, 0.88, 0.968])
        broken = growth_from_log(pd.Series([0.1, np.nan, 0.1]))
        self.assertTrue(broken.iloc[1:].isna().all())
        np.testing.assert_allclose(growth_from_log(np.log([[2.0, 1.0], [0.5, 1.0]])), [[2, 1], [1, 1]])


if __name__ == "__main__":
    unittest.main()
