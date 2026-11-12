import unittest

import numpy as np
import pandas as pd

from data_loader import (
    build_export_table, calculate_daily_returns, find_missing_prices, groups,
    select_market_window, stocks, validate_prices,
)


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
            self.assertAlmostEqual(result[stock].iloc[1], 0.02)
            self.assertAlmostEqual(result[stock].iloc[2], 101 / 102 - 1)
            self.assertAlmostEqual(result[stock].iloc[3], 103 / 101 - 1)

    def test_missing_price_invalidates_both_adjacent_returns(self):
        self.prices.loc[self.prices.index[1], "ASML"] = np.nan
        result = calculate_daily_returns(self.prices)
        self.assertTrue(result["ASML"].iloc[:3].isna().all())
        self.assertAlmostEqual(result["ASML"].iloc[3], 103 / 101 - 1)
        self.assertAlmostEqual(result["META"].iloc[1], 0.02)
        report = find_missing_prices(validate_prices(self.prices))
        self.assertEqual(report.to_dict("records"), [
            {"Date": pd.Timestamp("2026-11-06"), "Stock": "ASML"},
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
                self.prices["ASML"] = values
                result = calculate_daily_returns(self.prices)
                for i in range(1, 4):
                    if pd.isna(values[i]) or pd.isna(values[i - 1]):
                        self.assertTrue(pd.isna(result["ASML"].iloc[i]))
                    else:
                        self.assertAlmostEqual(result["ASML"].iloc[i], values[i] / values[i - 1] - 1)

    def test_missing_stock_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing stock columns: KHC"):
            calculate_daily_returns(self.prices.drop(columns="KHC"))

    def test_invalid_prices_report_stock_and_date(self):
        for value in (0, -1, np.inf, -np.inf, "bad", True):
            with self.subTest(value=value):
                data = self.prices.astype(object)
                data.iloc[1, 0] = value
                with self.assertRaisesRegex(ValueError, "ASML on 2026-11-06"):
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
        data = pd.concat([self.prices, self.prices[["ASML"]]], axis=1)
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
                self.assertAlmostEqual(result["ASML"].iloc[1], 0.1)
        close_only = pd.concat({"Close": self.prices}, axis=1)
        self.assertAlmostEqual(calculate_daily_returns(close_only)["ASML"].iloc[1], 0.02)

    def test_adjusted_missing_price_does_not_fall_back_to_close(self):
        adjusted = self.prices.copy()
        adjusted.iloc[1, 0] = np.nan
        data = pd.concat({"Close": self.prices, "Adj Close": adjusted}, axis=1)
        self.assertTrue(calculate_daily_returns(data)["ASML"].iloc[1:3].isna().all())

    def test_date_column_and_original_groups(self):
        data = self.prices.rename_axis("Date").reset_index()
        result = calculate_daily_returns(data)
        self.assertAlmostEqual(result["ASML"].iloc[1], 0.02)
        self.assertEqual(len(groups), 15)
        self.assertEqual(groups[0], ("ASML", "META", "KO", "CVX"))
        self.assertTrue(all(len(group) == 4 for group in groups))
        pd.testing.assert_frame_equal(data, self.prices.rename_axis("Date").reset_index())

    def test_export_contains_both_numeric_units(self):
        result = build_export_table(calculate_daily_returns(self.prices))
        self.assertEqual(result.shape, (4, 12))
        for stock in stocks:
            self.assertAlmostEqual(result[f"{stock}_Return"].iloc[1], 0.02)
            self.assertAlmostEqual(result[f"{stock}_Return_Pct"].iloc[1], 2.00)
            self.assertTrue(pd.api.types.is_numeric_dtype(result[f"{stock}_Return_Pct"]))
            self.assertTrue(pd.isna(result[f"{stock}_Return_Pct"].iloc[0]))

    def test_live_window_includes_baseline_and_missing_whole_session(self):
        import exchange_calendars as xcals

        calendar = xcals.get_calendar("XNYS", start="2025-10-20", end="2026-11-10")
        sessions = calendar.sessions_in_range("2025-10-20", "2026-11-10")
        prices = pd.DataFrame(100.0, index=sessions, columns=stocks)
        prices.loc["2025-11-10"] = 102.0
        prices = prices.drop(pd.Timestamp("2026-01-05"))
        selected, missing = select_market_window(prices, calendar, sessions)
        self.assertEqual(selected.index[0], pd.Timestamp("2025-11-07"))
        result = calculate_daily_returns(selected).iloc[1:]
        self.assertEqual(result.index[0], pd.Timestamp("2025-11-10"))
        self.assertEqual(result.index[-1], pd.Timestamp("2026-11-10"))
        np.testing.assert_allclose(result.iloc[0], 0.02)
        self.assertTrue(result.loc["2026-01-05":"2026-01-06"].isna().all().all())
        self.assertEqual(len(missing), 6)
        self.assertEqual(set(missing["Stock"]), set(stocks))

    def test_latest_incomplete_session_is_reported_and_excluded(self):
        import exchange_calendars as xcals

        calendar = xcals.get_calendar("XNYS", start="2025-10-20", end="2026-11-10")
        sessions = calendar.sessions_in_range("2025-10-20", "2026-11-10")
        prices = pd.DataFrame(100.0, index=sessions, columns=stocks)
        prices.loc["2026-11-10", "KHC"] = np.nan
        selected, missing = select_market_window(prices, calendar, sessions)
        self.assertEqual(selected.index[-1], pd.Timestamp("2026-11-09"))
        self.assertEqual(missing.to_dict("records"), [
            {"Date": pd.Timestamp("2026-11-10"), "Stock": "KHC"},
        ])


if __name__ == "__main__":
    unittest.main()
