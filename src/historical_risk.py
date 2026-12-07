"""Estimate one-day historical VaR from the project's saved decimal log returns."""

#   คำนวณค่า Historical Value at Risk (VaR) ระยะเวลา 1 วัน

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import DATA_DIR, stocks

# อ่านCSVของผลตอบแทนรายวัน ตรวจสอบความถูกต้องของวันที่ ตรวจสอบค่าของreturnให้อยู่ในช่วงที่เป็นไปได้
def load_daily_returns(path: Path) -> pd.DataFrame:
    """Load only *_Return columns, keeping missing observations for reporting."""
    data = pd.read_csv(path)
    required = ["Date"] + [f"{stock}_Return" for stock in stocks]
    missing_columns = [column for column in required if column not in data.columns]
    if missing_columns:
        raise ValueError("Missing columns: " + ", ".join(missing_columns))
    if data.empty:
        raise ValueError("The daily returns file is empty.")

    # Accept ISO dates and Excel-exported day/month/year, never infer month/day.
    date_text = data["Date"].astype("string")
    iso = pd.to_datetime(date_text.where(date_text.str.fullmatch(r"\d{4}-\d{2}-\d{2}")),
                         format="%Y-%m-%d", errors="coerce")
    european = pd.to_datetime(date_text.where(date_text.str.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}")),
                              format="%d/%m/%Y", errors="coerce")
    dates = pd.DatetimeIndex(iso.fillna(european))
    if dates.isna().any():
        raise ValueError("Invalid or missing dates in the daily returns file.")
    if dates.has_duplicates:
        raise ValueError("Duplicate dates in the daily returns file.")
    if not dates.is_monotonic_increasing:
        raise ValueError("Dates must be sorted from oldest to newest.")

    returns = pd.DataFrame(index=dates)
    returns.index.name = "Date"
    for stock in stocks:
        original = data[f"{stock}_Return"]
        values = pd.to_numeric(original, errors="coerce")
        # log return ไม่มีขอบล่าง จึงตรวจแค่ว่าเป็นตัวเลขจำกัด
        invalid = original.notna() & (values.isna() | ~np.isfinite(values))
        if invalid.any():
            bad_dates = dates[invalid].strftime("%Y-%m-%d")
            raise ValueError(f"Invalid decimal log returns for {stock} on {', '.join(bad_dates)}.")
        returns[stock] = values.to_numpy(dtype=float)
    return returns

# คำนวณ VaR แบบย้อนหลัง ใช้linear
def historical_var(returns: pd.Series, confidence: float) -> tuple[float, float]:
    """Return the lower log-return quantile and its negative (loss-based VaR, log units).

    All historical observations have equal weight. Use linear interpolation,
    matching NumPy's default and Excel PERCENTILE.INC. Preserve signed VaR:
    negative VaR means the estimated threshold is still a gain.
    The money lost at the threshold is 1 - exp(-VaR) of the position.
    """
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1, exclusive.")
    values = returns.dropna().to_numpy(dtype=float)
    if len(values) == 0:
        raise ValueError("Historical VaR needs at least one valid return.")
    if not np.isfinite(values).all():
        raise ValueError("Returns must be finite decimal log returns.")
    quantile = float(np.quantile(values, 1 - confidence, method="linear"))
    return quantile, -quantile


def summarize_historical_var(
    returns: pd.DataFrame, confidence_levels=(0.95, 0.99),
) -> pd.DataFrame:
    """Summarize each stock using its available historical daily observations."""
    records = []
    for stock in stocks:
        observed = returns[stock].dropna()
        for confidence in confidence_levels:
            quantile, var = historical_var(observed, confidence)
            records.append({
                "Stock": stock,
                "Confidence": confidence,
                "Confidence_Pct": confidence * 100,
                "Horizon_Days": 1,
                "Total_Rows": len(returns),
                "Observations": len(observed),
                "Dropped_Rows": len(returns) - len(observed),
                "Start_Date": observed.index.min().strftime("%Y-%m-%d"),
                "End_Date": observed.index.max().strftime("%Y-%m-%d"),
                "Quantile_Method": "linear",
                "Return_Quantile": quantile,
                "Return_Quantile_Pct": quantile * 100,
                "VaR": var,
                "VaR_Pct": var * 100,
            })
    return pd.DataFrame(records)


def build_readable_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Place confidence levels side by side, with one numeric row per stock."""
    var_columns = summary.pivot(index="Stock", columns="Confidence_Pct", values="VaR_Pct")
    var_columns.columns = [f"VaR_{confidence:g}_Pct" for confidence in var_columns.columns]
    metadata = summary.drop_duplicates("Stock").set_index("Stock")
    metadata = metadata[["Observations", "Dropped_Rows", "Start_Date", "End_Date"]]
    result = var_columns.join(metadata).reindex(stocks).reset_index()
    result.columns.name = None
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--returns", type=Path, default=DATA_DIR / "daily_returns.csv")
    parser.add_argument("--confidence", nargs="+", type=float, default=[0.95, 0.99])
    args = parser.parse_args()
    try:
        returns = load_daily_returns(args.returns)
        summary = summarize_historical_var(returns, args.confidence)
        readable_summary = build_readable_summary(summary)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Historical VaR failed: {error}\n")

    missing = returns.isna()
    missing_records = [
        {"Date": date.strftime("%Y-%m-%d"), "Stock": stock}
        for date, row in missing.iterrows() for stock in stocks if row[stock]
    ]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = DATA_DIR / "historical_var.csv"
    readable_summary.to_csv(output_path, index=False, encoding="utf-8-sig", float_format="%.4f")
    print("Input:", args.returns.resolve())
    print(f"Historical sample: {returns.index[0]:%Y-%m-%d} to {returns.index[-1]:%Y-%m-%d}")
    print("Rows:", len(returns))
    print("Horizon: 1 trading day; quantile method: linear; observations equally weighted")
    print("Missing returns excluded separately for each stock:")
    print(pd.DataFrame(missing_records).to_string(index=False) if missing_records else "None")
    print(readable_summary.to_string(
        index=False, float_format=lambda value: f"{value:.4f}",
    ))
    print("Output:", output_path)


if __name__ == "__main__":
    main()
