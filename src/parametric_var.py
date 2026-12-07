"""Estimate one-day parametric (variance-covariance) VaR from the project's saved decimal log returns."""

# คำนวณค่า Parametric VaR ระยะเวลา 1 วัน
# สมมติว่า log return รายวันกระจายตัวแบบปกติ: VaR = -(ค่าเฉลี่ย - z x ส่วนเบี่ยงเบนมาตรฐาน)
# VaR อยู่ในหน่วย log return เงินที่เสียจริง = 1 - e^(-VaR)
# ใช้อินพุตและรูปแบบผลลัพธ์เดียวกับ historical_risk.py เพื่อนำไปเทียบ/รวมกันได้

import argparse
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from data_loader import DATA_DIR, stocks
from historical_risk import load_daily_returns  # ใช้ตัวอ่านไฟล์เดียวกับ Historical VaR


def parametric_var(returns: pd.Series, confidence: float) -> tuple[float, float]:
    """Return the normal-model lower return quantile and its negative (loss-based VaR).

    Uses the sample mean and sample standard deviation (ddof=1) of the observed
    daily returns. Same return shape as historical_var(): (quantile, var), so
    the two functions can be swapped. Negative VaR means the estimated threshold
    is still a gain.
    """
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1, exclusive.")
    values = returns.dropna().to_numpy(dtype=float)
    if len(values) < 2:
        raise ValueError("Parametric VaR needs at least two valid returns.")
    if not np.isfinite(values).all():
        raise ValueError("Returns must be finite decimal log returns.")
    mean = float(values.mean())
    sigma = float(values.std(ddof=1))
    z = NormalDist().inv_cdf(1 - confidence)  # ค่าลบ เช่น -1.645 ที่ 95%
    quantile = mean + z * sigma
    return quantile, -quantile


def summarize_parametric_var(
    returns: pd.DataFrame, confidence_levels=(0.95, 0.99),
) -> pd.DataFrame:
    """Summarize each stock using its available daily observations."""
    records = []
    for stock in stocks:
        observed = returns[stock].dropna()
        for confidence in confidence_levels:
            quantile, var = parametric_var(observed, confidence)
            records.append({
                "Stock": stock,
                "Confidence": confidence,
                "Confidence_Pct": confidence * 100,
                "Horizon_Days": 1,
                "Observations": len(observed),
                "Mean": float(observed.mean()),
                "Std": float(observed.std(ddof=1)),
                "Z": NormalDist().inv_cdf(1 - confidence),
                "Return_Quantile": quantile,
                "VaR": var,
                "VaR_Pct": var * 100,
            })
    return pd.DataFrame(records)


def build_readable_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Place confidence levels side by side, with one numeric row per stock."""
    var_columns = summary.pivot(index="Stock", columns="Confidence_Pct", values="VaR_Pct")
    var_columns.columns = [f"ParamVaR_{confidence:g}_Pct" for confidence in var_columns.columns]
    metadata = summary.drop_duplicates("Stock").set_index("Stock")[["Observations", "Mean", "Std"]]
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
        summary = summarize_parametric_var(returns, args.confidence)
        readable = build_readable_summary(summary)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Parametric VaR failed: {error}\n")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = DATA_DIR / "parametric_var.csv"
    readable.to_csv(output_path, index=False, encoding="utf-8-sig", float_format="%.6f")
    print("Input:", args.returns.resolve())
    print(f"Sample: {returns.index[0]:%Y-%m-%d} to {returns.index[-1]:%Y-%m-%d} | rows: {len(returns)}")
    print("Horizon: 1 trading day; normal distribution; sample mean and std (ddof=1)")
    print(readable.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("Output:", output_path)


if __name__ == "__main__":
    main()
