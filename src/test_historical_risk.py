import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import stocks
from historical_risk import (
    build_readable_summary, historical_var, load_daily_returns, summarize_historical_var,
)


class HistoricalRiskTests(unittest.TestCase):
    def setUp(self):
        self.returns = pd.DataFrame(
            {stock: [-0.10, -0.05, 0.0, 0.05, 0.10] for stock in stocks},
            index=pd.date_range("2026-11-02", periods=5, freq="B"),
        )

    def test_hand_calculated_linear_percentiles(self):
        summary = summarize_historical_var(self.returns)
        self.assertEqual(len(summary), 12)
        for stock in stocks:
            rows = summary.loc[summary["Stock"] == stock]
            np.testing.assert_allclose(rows["Return_Quantile"], [-0.09, -0.098])
            np.testing.assert_allclose(rows["VaR"], [0.09, 0.098])
            np.testing.assert_allclose(rows["VaR_Pct"], [9.0, 9.8])
        self.assertTrue((summary["Horizon_Days"] == 1).all())
        self.assertTrue((summary["Observations"] == 5).all())

    def test_missing_observation_excluded_for_only_affected_stock(self):
        self.returns.iloc[0, 0] = np.nan
        summary = summarize_historical_var(self.returns, [0.95])
        asml = summary.loc[summary["Stock"] == "ASML"].iloc[0]
        self.assertEqual(asml["Observations"], 4)
        self.assertEqual(asml["Dropped_Rows"], 1)
        self.assertAlmostEqual(asml["VaR"], 0.0425)
        self.assertTrue((summary.loc[summary["Stock"] != "ASML", "Observations"] == 5).all())

    def test_readable_export_keeps_numeric_units_and_custom_confidence(self):
        for levels, columns in (
            ([0.95, 0.99], ["VaR_95_Pct", "VaR_99_Pct"]),
            ([0.975], ["VaR_97.5_Pct"]),
        ):
            with self.subTest(levels=levels):
                summary = summarize_historical_var(self.returns, levels)
                readable = build_readable_summary(summary)
                self.assertEqual(readable["Stock"].tolist(), stocks)
                self.assertEqual(readable.columns.tolist(), [
                    "Stock", *columns, "Observations", "Dropped_Rows", "Start_Date", "End_Date",
                ])
                for level, column in zip(levels, columns):
                    expected = summary.loc[summary["Confidence"].eq(level), "VaR_Pct"]
                    np.testing.assert_allclose(readable[column], expected)
                    self.assertTrue(pd.api.types.is_numeric_dtype(readable[column]))
                self.assertTrue(readable["Observations"].eq(5).all())

    def test_all_gain_sample_preserves_signed_var(self):
        quantile, var = historical_var(pd.Series([0.01, 0.02, 0.03]), 0.95)
        self.assertAlmostEqual(quantile, 0.011)
        self.assertAlmostEqual(var, -0.011)

    def test_invalid_confidence_empty_and_invalid_returns(self):
        for confidence in (0, 1, -0.5, np.nan):
            with self.subTest(confidence=confidence), self.assertRaises(ValueError):
                historical_var(self.returns["ASML"], confidence)
        for values in ([np.nan], [np.inf], [-np.inf]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                historical_var(pd.Series(values), 0.95)

    def test_log_returns_below_minus_one_are_accepted(self):
        # log return ไม่มีขอบล่าง: -1.1 = ราคาลดลงเหลือ e^-1.1 (ขาดทุน 66.7%)
        quantile, var = historical_var(pd.Series([-1.1, 0.0, 0.1]), 0.95)
        self.assertAlmostEqual(quantile, -0.99)
        self.assertAlmostEqual(var, 0.99)
        self.assertAlmostEqual(-np.expm1(-var), 1 - np.exp(-0.99))

    def write_and_load(self, data):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "returns.csv"
            data.to_csv(path, index=False)
            return load_daily_returns(path)

    def input_table(self):
        data = self.returns.add_suffix("_Return").rename_axis("Date").reset_index()
        for stock in stocks:
            data[f"{stock}_Return_Pct"] = data[f"{stock}_Return"] * 100
        return data

    def test_loader_uses_decimal_columns_and_preserves_blanks(self):
        data = self.input_table()
        data.loc[0, "ASML_Return"] = np.nan
        loaded = self.write_and_load(data)
        self.assertTrue(pd.isna(loaded["ASML"].iloc[0]))
        self.assertAlmostEqual(loaded["META"].iloc[0], -0.10)
        self.assertEqual(loaded.columns.tolist(), stocks)

    def test_loader_rejects_invalid_dates_columns_and_values(self):
        data = self.input_table()
        bad_tables = [data.drop(columns="KHC_Return"), data.iloc[::-1], data.iloc[:0]]
        for field, value in (("Date", "bad"), ("Date", "2026-11-03"),
                             ("ASML_Return", "bad"), ("ASML_Return", np.inf)):
            invalid = data.astype(object).copy()
            invalid.loc[0, field] = value
            bad_tables.append(invalid)
        for invalid in bad_tables:
            with self.subTest(data=invalid), self.assertRaises(ValueError):
                self.write_and_load(invalid)

    def test_loader_accepts_log_returns_below_minus_one(self):
        data = self.input_table()
        data.loc[0, "ASML_Return"] = -1.5
        self.assertAlmostEqual(self.write_and_load(data)["ASML"].iloc[0], -1.5)


if __name__ == "__main__":
    unittest.main()
