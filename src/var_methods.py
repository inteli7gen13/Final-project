"""Combine historical and parametric VaR into one selectable measure, and compare them per stock."""

# รวม Historical VaR กับ Parametric VaR ให้เลือกใช้ได้ในที่เดียว
#   historical : ดูวันแย่จริงในอดีต (percentile ของ return)
#   parametric : สมมติ return กระจายแบบปกติ (สูตรจากค่าเฉลี่ยและส่วนเบี่ยงเบนมาตรฐาน)
#   average    : ค่าเฉลี่ยของสองวิธี
#   max        : ค่าที่สูงกว่าของสองวิธี (ระมัดระวังที่สุด)
#   monte_carlo: สุ่ม normal จาก mean/std ของ series ที่ส่งเข้ามา (horizon 1 วัน, seed คงที่ ผลซ้ำได้)
# grid_search.py เรียกใช้ var_by_method() จากไฟล์นี้

import argparse
from pathlib import Path

import pandas as pd

from data_loader import DATA_DIR, stocks
from historical_risk import load_daily_returns, historical_var
from monte_carlo import monte_carlo_var, simulate_normal
from parametric_var import parametric_var

METHODS = ("historical", "parametric", "average", "max", "monte_carlo")
MC_SIMS = 10000  # จำนวนรอบจำลองของ "monte_carlo" ใน var_by_method
MC_SEED = 42     # seed คงที่ ผลเท่าเดิมทุกครั้ง


def var_by_method(returns: pd.Series, confidence: float, method: str = "historical") -> tuple[float, float]:
    """Return (return_quantile, var) for the chosen method; same shape as historical_var()."""
    if method not in METHODS:
        raise ValueError("method must be one of: " + ", ".join(METHODS))
    if method == "historical":
        return historical_var(returns, confidence)
    if method == "parametric":
        return parametric_var(returns, confidence)
    if method == "monte_carlo":
        if not 0 < confidence < 1:
            raise ValueError("Confidence must be between 0 and 1, exclusive.")
        simulated = simulate_normal(returns.dropna().to_numpy(dtype=float), MC_SIMS, 1, MC_SEED)[:, 0, 0]
        return monte_carlo_var(simulated, confidence)
    hist = historical_var(returns, confidence)[1]
    param = parametric_var(returns, confidence)[1]
    var = (hist + param) / 2 if method == "average" else max(hist, param)
    return -var, var


def compare_var(returns: pd.DataFrame, method: str, confidence_levels=(0.95, 0.99)) -> pd.DataFrame:
    """One row per stock: historical, parametric, their gap, and the chosen combined VaR (in %)."""
    rows = []
    for stock in stocks:
        observed = returns[stock].dropna()
        row = {"Stock": stock}
        for confidence in confidence_levels:
            pct = f"{confidence * 100:g}"
            hist = historical_var(observed, confidence)[1] * 100
            param = parametric_var(observed, confidence)[1] * 100
            row[f"Hist_{pct}"] = hist
            row[f"Param_{pct}"] = param
            row[f"Diff_{pct}"] = hist - param  # บวก = Historical สูงกว่า (หางหนากว่า bell curve)
            row[f"Combined_{pct}"] = var_by_method(observed, confidence, method)[1] * 100
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--returns", type=Path, default=DATA_DIR / "daily_returns.csv")
    parser.add_argument("--method", choices=METHODS, default="average", help="combined VaR method")
    parser.add_argument("--confidence", nargs="+", type=float, default=[0.95, 0.99])
    args = parser.parse_args()
    try:
        returns = load_daily_returns(args.returns)
        table = compare_var(returns, args.method, args.confidence)
    except (ValueError, OSError) as error:
        parser.exit(1, f"VaR comparison failed: {error}\n")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = DATA_DIR / "var_comparison.csv"
    table.to_csv(output_path, index=False, encoding="utf-8-sig", float_format="%.4f")
    print(f"Sample: {returns.index[0]:%Y-%m-%d} to {returns.index[-1]:%Y-%m-%d} | combined method: {args.method}")
    print("ค่าเป็น % ต่อวัน | Diff = Historical - Parametric (บวก = วันร่วงจริงแรงกว่าที่ bell curve คาด)")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("Output:", output_path)


if __name__ == "__main__":
    main()
