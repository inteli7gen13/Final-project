"""Grid search over 4-of-6 stock groups and weights, with a selectable VaR method."""

# เลือกกลุ่มหุ้น (4 จาก 6) และน้ำหนัก โดยใช้ log return รายวัน
# พอร์ต: r_p = ln(1 + Σ w_i (e^{r_i} - 1)) ห้ามเอา log return คูณน้ำหนักแล้วบวกตรง ๆ
# เลือกวิธี VaR ได้: historical / parametric / average / max (ดู var_methods.py)
# เลือกเป้าหมายได้: sharpe / min_var / min_vol / max_return

import argparse
from fractions import Fraction
from itertools import product
from math import lcm
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import DATA_DIR, stocks, groups, portfolio_log_returns
from historical_risk import load_daily_returns
from var_methods import METHODS, var_by_method

GOALS = {  # เป้าหมาย: (คอลัมน์ที่ใช้จัดอันดับ, เรียงน้อยไปมาก?)
    "sharpe": ("Sharpe", False),
    "min_var": ("VaR", True),
    "min_vol": ("Vol", True),
    "max_return": ("Return", False),
}


def weight_grid(n: int, units: int, min_u: int, max_u: int) -> np.ndarray:
    """All weight vectors on a grid (in integer units) that sum to 1."""
    def rec(left, k):
        if k == 1:
            if min_u <= left <= max_u:
                yield (left,)
            return
        for u in range(min_u, min(max_u, left) + 1):
            for rest in rec(left - u, k - 1):
                yield (u,) + rest
    return np.array(list(rec(units, n)), dtype=float) / units


def remainder_weight_grid(n: int, step: float, min_weight: float, max_weight: float) -> np.ndarray:
    """Grid n-1 weights from the minimum; rotate the remainder, then deduplicate.

    Integer arithmetic preserves the requested step and bounds even when the
    step does not divide 100%, e.g. 5, 8, ..., 35% with a 3 percentage-point step.
    """
    if not isinstance(n, int) or n < 1:
        raise ValueError("Number of stocks must be a positive integer.")
    if not np.isfinite([step, min_weight, max_weight]).all():
        raise ValueError("Weight settings must be finite.")
    if not 0 < step <= 1 or not 0 <= min_weight <= max_weight <= 1:
        raise ValueError("Require 0 < step <= 1 and 0 <= min_weight <= max_weight <= 1.")
    fractions = [Fraction(str(x)) for x in (step, min_weight, max_weight)]
    units = lcm(*(x.denominator for x in fractions))
    increment, low, high = [int(x * units) for x in fractions]
    candidates = set()
    for remainder in range(n):
        other = [i for i in range(n) if i != remainder]
        for fixed in product(range(low, high + 1, increment), repeat=n - 1):
            rest = units - sum(fixed)
            if low <= rest <= high:
                row = [0] * n
                for i, value in zip(other, fixed):
                    row[i] = value
                row[remainder] = rest
                candidates.add(tuple(row))
    return np.array(sorted(candidates), dtype=float).reshape(-1, n) / units


def portfolio_metrics(port: pd.Series, rf: float, method: str = "historical", level: float = 0.95) -> dict:
    """Annualized return/vol/Sharpe plus 1-day VaR (chosen method) and CVaR of a log-return series.

    Return = mean x 252 and Vol = std x sqrt(252) of daily log returns.
    VaR95 / VaR99 are always reported; VaR is the one at `level` and drives the
    cap and the min_var goal. CVaR is the average log return on days worse than VaR
    (same log units as VaR).
    """
    ann_ret = port.mean() * 252
    vol = port.std(ddof=1) * np.sqrt(252)
    var95 = var_by_method(port, 0.95, method)[1]
    var99 = var_by_method(port, 0.99, method)[1]
    var = var_by_method(port, level, method)[1]
    tail = port[port <= -var]
    return {
        "Return": ann_ret,
        "Vol": vol,
        "Sharpe": (ann_ret - rf) / vol if vol > 0 else np.nan,
        "VaR": var,
        "VaR95": var95,
        "VaR99": var99,
        "CVaR": -tail.mean() if len(tail) else var,
    }


def evaluate_weights(returns: pd.DataFrame, weights: np.ndarray, rf: float, method: str, level: float) -> dict:
    """Evaluate a six-element weight vector (zeros for unused stocks) on any return window."""
    port = portfolio_log_returns(returns[stocks], weights)
    return portfolio_metrics(port, rf, method, level)


def show(table: pd.DataFrame) -> str:
    """Format return/vol/VaR columns as percentages and Sharpe as a plain number."""
    out = table.copy()
    for col in ("Return", "Vol", "VaR", "VaR95", "VaR99", "CVaR"):
        if col in out:
            out[col] = (out[col] * 100).map("{:.2f}%".format)
    if "Sharpe" in out:
        out["Sharpe"] = out["Sharpe"].map("{:.2f}".format)
    return out.to_string()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--returns", type=Path, default=DATA_DIR / "daily_returns.csv")
    parser.add_argument("--var-method", choices=METHODS, default="historical",
                        help="historical / parametric / average / max")
    parser.add_argument("--var-level", type=float, default=0.95, help="VaR confidence for cap and min_var goal")
    parser.add_argument("--goal", choices=list(GOALS), default="sharpe")
    parser.add_argument("--step", type=float, default=0.10, help="weight step, e.g. 0.10 = 10%%")
    parser.add_argument("--min-weight", type=float, default=0.10, help="min weight per chosen stock")
    parser.add_argument("--max-weight", type=float, default=0.40, help="max weight per stock")
    parser.add_argument("--max-var", type=float, default=None,
                        help="optional cap on daily VaR at --var-level (decimal, e.g. 0.02 = 2%%)")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--rf", type=float, default=0.02, help="annual risk-free rate")
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()

    try:
        returns = load_daily_returns(args.returns)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Cannot load returns: {error}\n")

    # พอร์ตต้องมี return ครบทุกตัวในวันนั้น จึงตัดวันที่มี NaN ออก
    before = len(returns)
    returns = returns.dropna()
    split = int(len(returns) * args.train_ratio)
    train, test = returns.iloc[:split], returns.iloc[split:]
    print(f"Rows: {before} (dropped {before - len(returns)} with missing returns)")
    print(f"Train: {train.index[0]:%Y-%m-%d} to {train.index[-1]:%Y-%m-%d} ({len(train)} days)")
    print(f"Test : {test.index[0]:%Y-%m-%d} to {test.index[-1]:%Y-%m-%d} ({len(test)} days)")
    print(f"VaR method: {args.var_method} | VaR level: {args.var_level:.0%} | goal: {args.goal}")

    k = len(groups[0])
    try:
        W = remainder_weight_grid(k, args.step, args.min_weight, args.max_weight)
    except ValueError as error:
        parser.error(str(error))
    if len(W) == 0:
        parser.exit(1, "No weight combination satisfies the min/max weight limits.\n")
    print(f"Groups: {len(groups)} | weight sets per group: {len(W)} | total: {len(groups) * len(W)}")

    # ---- รัน grid search บนข้อมูล train ----
    records = []
    for group in groups:
        # วัน x ชุดน้ำหนัก: แปลงเป็น simple ถ่วงน้ำหนัก แล้วแปลงกลับเป็น log
        P = portfolio_log_returns(train[list(group)].to_numpy(), W)
        for j, w in enumerate(W):
            port = pd.Series(P[:, j], index=train.index)
            row = {"Group": "+".join(group)}
            row.update({s: 0.0 for s in stocks})
            row.update(dict(zip(group, w)))
            row.update(portfolio_metrics(port, args.rf, args.var_method, args.var_level))
            records.append(row)
    results = pd.DataFrame(records)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(DATA_DIR / "grid_search_results.csv", index=False,
                   encoding="utf-8-sig", float_format="%.6f")

    candidates = results
    if args.max_var is not None:
        candidates = results[results["VaR"] <= args.max_var]
        print(f"Portfolios with VaR <= {args.max_var:.2%}: {len(candidates)} of {len(results)}")
        if candidates.empty:
            parser.exit(1, "No portfolio satisfies the VaR limit. Raise --max-var.\n")

    col, ascending = GOALS[args.goal]
    top = candidates.sort_values(col, ascending=ascending).head(args.top).reset_index(drop=True)

    # ---- นำ top ไปทดสอบกับข้อมูล test ----
    test_rows = [evaluate_weights(test, row[stocks].to_numpy(dtype=float), args.rf,
                                  args.var_method, args.var_level)
                 for _, row in top.iterrows()]
    test_df = pd.DataFrame(test_rows)
    summary = top[["Group"] + stocks].copy()
    for name in ("Sharpe", "VaR", "CVaR"):
        summary[f"Train_{name}"] = top[name]
        summary[f"Test_{name}"] = test_df[name]
    summary.to_csv(DATA_DIR / "grid_search_top.csv", index=False,
                   encoding="utf-8-sig", float_format="%.6f")

    best = top.iloc[0]
    w_best = best[stocks].to_numpy(dtype=float)
    equal = np.full(len(stocks), 1 / len(stocks))
    compare = pd.DataFrame({
        "Best (train)": evaluate_weights(train, w_best, args.rf, args.var_method, args.var_level),
        "Best (test)": evaluate_weights(test, w_best, args.rf, args.var_method, args.var_level),
        "Equal 6 (train)": evaluate_weights(train, equal, args.rf, args.var_method, args.var_level),
        "Equal 6 (test)": evaluate_weights(test, equal, args.rf, args.var_method, args.var_level),
    }).T

    print(f"\nBest portfolio (goal: {args.goal}, selected on train):")
    print("  " + ", ".join(f"{s} {best[s]:.0%}" for s in stocks if best[s] > 0))
    print(f"\nBest vs equal-weight, train and test (VaR = {args.var_method} at {args.var_level:.0%}):")
    print(show(compare))
    print(f"\nTop {len(top)} on train, with test Sharpe/VaR beside them:")
    shown = summary.copy()
    for s in stocks:
        shown[s] = (shown[s] * 100).round(0).astype(int).astype(str) + "%"
    for name in ("Train_VaR", "Test_VaR", "Train_CVaR", "Test_CVaR"):
        shown[name] = (shown[name] * 100).map("{:.2f}%".format)
    for name in ("Train_Sharpe", "Test_Sharpe"):
        shown[name] = shown[name].map("{:.2f}".format)
    print(shown.to_string(index=False))
    print("\nSaved:", DATA_DIR / "grid_search_results.csv")
    print("Saved:", DATA_DIR / "grid_search_top.csv")


if __name__ == "__main__":
    main()
