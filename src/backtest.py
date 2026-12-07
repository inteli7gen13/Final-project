"""Backtest a train-selected portfolio and rolling stock VaR on saved returns."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import (
    DATA_DIR, PROJECT_DIR, REPORT_DIR, groups, growth_from_log, log_to_simple,
    simple_to_log, stocks,
)
from export_dashboard_data import search
from grid_search import GOALS, weight_grid
from historical_risk import load_daily_returns
from var_methods import METHODS, var_by_method

LEVELS = (0.95, 0.99)
STOCK_METHODS = ("historical", "parametric")


def split_returns(returns, train_ratio):
    """Split original dated rows before excluding any missing training values."""
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1.")
    if not isinstance(returns.index, pd.DatetimeIndex) or returns.index.hasnans:
        raise ValueError("Returns need a valid DatetimeIndex.")
    if returns.index.has_duplicates or not returns.index.is_monotonic_increasing:
        raise ValueError("Dates must be unique and sorted oldest to newest.")
    if not set(stocks).issubset(returns.columns):
        raise ValueError("Returns must contain all six project stocks.")
    values = returns[stocks].to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("Returns must be finite decimal log returns, or missing.")
    split = int(len(returns) * train_ratio)
    if split < 2 or len(returns) - split < 2:
        raise ValueError("Need at least two rows in both train and test.")
    return returns.iloc[:split].copy(), returns.iloc[split:].copy()


def make_grid(step, min_weight, max_weight):
    """Validate the grid without silently rounding the requested constraints."""
    if not np.isfinite([step, min_weight, max_weight]).all():
        raise ValueError("Weight settings must be finite.")
    if not 0 < step <= 1 or not 0 < min_weight <= max_weight <= 1:
        raise ValueError("Require 0 < step <= 1 and 0 < min_weight <= max_weight <= 1.")
    units, low, high = 1 / step, min_weight / step, max_weight / step
    if not all(np.isclose(x, round(x), rtol=0, atol=1e-10) for x in (units, low, high)):
        raise ValueError("step must divide 1; min/max weights must be multiples of step.")
    grid = weight_grid(len(groups[0]), round(units), round(low), round(high))
    if grid.size == 0:
        raise ValueError("No four-stock weights satisfy the limits.")
    return grid


def portfolio_returns(returns, weights):
    """Daily portfolio log return ln(1 + sum w_i (e^r_i - 1)) at constant target weights.

    Constant target weights imply daily rebalancing; unused stocks may be missing.
    A missing return of any used stock makes that day NaN (min_count).
    """
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (len(stocks),) or not np.isfinite(weights).all():
        raise ValueError("Need six finite portfolio weights.")
    if (weights < 0).any() or not np.isclose(weights.sum(), 1):
        raise ValueError("Portfolio weights must be nonnegative and sum to 1.")
    active = weights > 0
    columns = np.asarray(stocks)[active].tolist()
    simple = log_to_simple(returns[columns]).mul(weights[active]).sum(axis=1, min_count=len(columns))
    return simple_to_log(simple)


def equity_and_drawdown(returns):
    """Include an initial value of 1; an unknown daily return breaks the equity path.

    Equity = exp(cumsum(log return)).
    """
    equity = growth_from_log(returns)
    peak = equity.clip(lower=1).cummax()
    return equity, equity / peak - 1


def rolling_stock_var(returns, test_start, lookback):
    """Use exactly the preceding lookback rows, excluding today's realized return."""
    if not isinstance(lookback, int) or lookback < 2 or lookback > test_start:
        raise ValueError("lookback must be an integer >= 2 and no longer than train.")
    records = []
    for position in range(test_start, len(returns)):
        history = returns.iloc[position - lookback:position]
        for stock in stocks:
            observed = int(history[stock].notna().sum())
            actual = returns[stock].iloc[position]
            for method in STOCK_METHODS:
                for confidence in LEVELS:
                    var = (var_by_method(history[stock], confidence, method)[1]
                           if observed == lookback else np.nan)
                    scored = pd.notna(actual) and pd.notna(var)
                    records.append({
                        "Date": returns.index[position], "Stock": stock, "Method": method,
                        "Confidence_Pct": confidence * 100,
                        "History_Start": history.index[0], "History_End": history.index[-1],
                        "History_Observations": observed, "Return": actual,
                        "Return_Pct": actual * 100, "VaR": var, "VaR_Pct": var * 100,
                        "Breach": int(actual < -var) if scored else pd.NA,
                    })
    daily = pd.DataFrame(records)
    daily["Breach"] = daily["Breach"].astype("Int64")
    summary = []
    for (stock, method, confidence), frame in daily.groupby(
        ["Stock", "Method", "Confidence_Pct"], sort=False,
    ):
        scored = frame["Breach"].dropna()
        n = len(scored)
        summary.append({
            "Stock": stock, "Method": method, "Confidence_Pct": confidence,
            "Test_Start": frame["Date"].iloc[0], "Test_End": frame["Date"].iloc[-1],
            "Lookback_Days": lookback, "Test_Days": len(frame), "Scored_Days": n,
            "Skipped_Days": len(frame) - n, "Breaches": int(scored.sum()),
            "Breach_Rate_Pct": scored.mean() * 100 if n else np.nan,
            "Expected_Rate_Pct": 100 - confidence,
            "Expected_Breaches": n * (1 - confidence / 100),
        })
    return daily, pd.DataFrame(summary)


def portfolio_backtest(train, test, allocations, rf, method):
    """Fix weights and VaR using train only, then score each dated test return."""
    daily_frames, summaries = [], []
    for name, weights in allocations.items():
        history = portfolio_returns(train, weights).dropna()
        if len(history) < 2:
            raise ValueError(f"{name} needs at least two complete training returns.")
        actual = portfolio_returns(test, weights)
        equity, drawdown = equity_and_drawdown(actual)
        complete = bool(actual.notna().all())
        observed = actual.dropna()
        vol = observed.std(ddof=1) * np.sqrt(252)
        annual_return = observed.mean() * 252
        frame = pd.DataFrame({
            "Date": test.index, "Portfolio": name, "Return": actual.to_numpy(),
            "Return_Pct": actual.to_numpy() * 100, "Value_Index": equity.to_numpy(),
            "Drawdown_Pct": drawdown.to_numpy() * 100,
        })
        row = {
            "Portfolio": name, "Test_Start": test.index[0], "Test_End": test.index[-1],
            "Test_Days": len(test), "Valid_Days": len(observed),
            "Missing_Days": int(actual.isna().sum()), "Equity_Complete": complete,
            "Total_Return_Pct": np.expm1(actual.sum()) * 100 if complete else np.nan,
            "Annual_Return_Pct": annual_return * 100, "Annual_Vol_Pct": vol * 100,
            "Sharpe": (annual_return - rf) / vol if vol > 0 else np.nan,
            "Max_Drawdown_Pct": drawdown.min() * 100 if complete else np.nan,
            "VaR_Method": method, "VaR_Train_Observations": len(history),
        }
        for confidence in LEVELS:
            label = str(round(confidence * 100))
            var = var_by_method(history, confidence, method)[1]
            breaches = pd.Series(pd.NA, index=frame.index, dtype="Int64")
            valid = frame["Return"].notna()
            breaches.loc[valid] = (frame.loc[valid, "Return"] < -var).astype(int)
            frame[f"VaR_{label}_Pct"] = var * 100
            frame[f"Breach_{label}"] = breaches
            row[f"Train_VaR_{label}_Pct"] = var * 100
            row[f"Breaches_{label}"] = int(breaches.sum())
            row[f"Breach_Rate_{label}_Pct"] = breaches.mean() * 100 if valid.any() else np.nan
            row[f"Expected_Breaches_{label}"] = len(observed) * (1 - confidence)
        daily_frames.append(frame)
        summaries.append(row)
    return pd.concat(daily_frames, ignore_index=True), pd.DataFrame(summaries)


def run_backtests(returns, train_ratio=0.7, lookback=126, step=0.1,
                  min_weight=0.1, max_weight=0.4, rf=0.02,
                  goal="sharpe", var_method="historical", var_level=0.95):
    train, test = split_returns(returns, train_ratio)
    if goal not in GOALS or var_method not in METHODS or not 0 < var_level < 1:
        raise ValueError("Invalid selection goal, VaR method, or confidence.")
    if not np.isfinite(rf):
        raise ValueError("rf must be finite.")
    if not isinstance(lookback, int) or not 2 <= lookback <= len(train):
        raise ValueError("lookback must be an integer >= 2 and no longer than train.")
    grid = make_grid(step, min_weight, max_weight)
    complete_train = train.dropna(subset=stocks)
    if len(complete_train) < 2:
        raise ValueError("Grid search needs at least two complete training rows.")
    results = search(complete_train, grid, rf, var_level, var_method)
    column, ascending = GOALS[goal]
    candidates = results[np.isfinite(results[column])]
    if candidates.empty:
        raise ValueError("No portfolio has a finite score for the selected goal.")
    best = candidates.sort_values(column, ascending=ascending, kind="stable").iloc[0]
    allocations = {
        "Selected": best[stocks].to_numpy(dtype=float),
        "Equal_6": np.full(len(stocks), 1 / len(stocks)),
    }
    stock_daily, stock_summary = rolling_stock_var(returns, len(train), lookback)
    portfolio_daily, portfolio_summary = portfolio_backtest(train, test, allocations, rf, var_method)
    weights = pd.DataFrame({"Stock": stocks, **{
        f"{name}_Weight_Pct": values * 100 for name, values in allocations.items()
    }})
    missing = pd.DataFrame([
        {"Date": date, "Stock": stock, "Period": "train" if date < test.index[0] else "test"}
        for date, row in returns[stocks].iterrows() for stock in stocks if pd.isna(row[stock])
    ], columns=["Date", "Stock", "Period"])
    meta = {
        "source": "Saved decimal daily log returns; no download performed by backtest.py",
        "return_type": "log return ln(P_t / P_t-1); VaR and breaches in log units",
        "data_start": str(returns.index[0].date()), "data_end": str(returns.index[-1].date()),
        "train_start": str(train.index[0].date()), "train_end": str(train.index[-1].date()),
        "test_start": str(test.index[0].date()), "test_end": str(test.index[-1].date()),
        "train_rows": len(train), "test_rows": len(test),
        "grid_complete_train_rows": len(complete_train), "missing_returns": len(missing),
        "train_ratio": train_ratio, "stock_lookback_rows": lookback,
        "stock_var_methods": list(STOCK_METHODS), "confidence_levels": list(LEVELS),
        "selection_goal": goal, "selection_var_level": var_level,
        "portfolio_var_method": var_method, "portfolio_var_forecast": "fixed from train",
        "annual_risk_free_rate": rf, "annualization_days": 252,
        "weight_step": step, "min_weight": min_weight, "max_weight": max_weight,
        "groups": len(groups), "candidates": len(results),
        "selected_group": best["Group"], "selected_train_score": float(best[column]),
        "selected_weights": dict(zip(stocks, allocations["Selected"].tolist())),
        "rebalancing": "daily to fixed target weights", "costs_and_slippage": "excluded",
        "notes": [
            "Train/test split is on original dates; portfolio selection uses train only.",
            "Stock VaR uses previous rows t-lookback through t-1; full lookback required.",
            "Missing realized returns are not scored; missing forecasts remain blank.",
            "No statistical pass/fail test; short test periods have few expected 99% exceptions.",
            "Portfolio log return = ln(1 + sum w_i (e^r_i - 1)); equity = exp(cumsum(r)).",
            "Money lost at VaR = 1 - exp(-VaR) of the position.",
            "CSV rows define sessions; entirely absent sessions cannot be inferred by this script.",
        ],
    }
    return {
        "backtest_stock_daily.csv": stock_daily, "backtest_stock_summary.csv": stock_summary,
        "backtest_portfolio_daily.csv": portfolio_daily,
        "backtest_portfolio_summary.csv": portfolio_summary,
        "backtest_weights.csv": weights, "backtest_missing_returns.csv": missing,
    }, meta


def save_plots(tables, meta, out_dir):
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".cache" / "matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    daily = tables["backtest_portfolio_daily.csv"]
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for name, frame in daily.groupby("Portfolio", sort=False):
        dates = [pd.Timestamp(meta["train_end"])] + frame["Date"].tolist()
        axes[0].plot(dates, [100.] + (frame["Value_Index"] * 100).tolist(), label=name)
        axes[1].plot(dates, [0.] + frame["Drawdown_Pct"].tolist(), label=name)
    axes[0].set_ylabel("Portfolio value (start = 100)")
    axes[1].set_ylabel("Drawdown")
    axes[1].yaxis.set_major_formatter(PercentFormatter(100))
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    axes[1].axhline(0, color="grey", linewidth=0.8)
    fig.suptitle("Out-of-sample portfolio backtest | daily rebalance | before costs")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_dir / "backtest_portfolio.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(14, 11), sharex=True)
    daily = tables["backtest_stock_daily.csv"]
    for ax, stock in zip(axes.flat, stocks):
        frame = daily[(daily["Stock"] == stock) & (daily["Method"] == "historical")]
        observed = frame[frame["Confidence_Pct"] == 95]
        ax.plot(observed["Date"], observed["Return_Pct"], color="steelblue", label="Daily return", linewidth=0.8)
        for confidence, color in ((95, "darkorange"), (99, "firebrick")):
            level = frame[frame["Confidence_Pct"] == confidence]
            ax.plot(level["Date"], -level["VaR_Pct"], color=color, label=f"-{confidence}% VaR", linewidth=1)
            breach = level[level["Breach"].eq(1).fillna(False)]
            ax.scatter(breach["Date"], breach["Return_Pct"], color=color, s=16)
        ax.axhline(0, color="grey", linewidth=0.7)
        ax.set_title(stock)
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle(f"Historical VaR backtest | prior {meta['stock_lookback_rows']} sessions | dots = breaches")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_dir / "backtest_stock_var.png", dpi=160)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--returns", type=Path, default=DATA_DIR / "daily_returns.csv")
    parser.add_argument("--out-dir", type=Path,
                        help="Optional folder for all outputs; default: CSV in data/, charts/JSON in reports/.")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--lookback", type=int, default=126)
    parser.add_argument("--goal", choices=list(GOALS), default="sharpe")
    parser.add_argument("--var-method", choices=METHODS, default="historical")
    parser.add_argument("--var-level", type=float, default=0.95)
    parser.add_argument("--step", type=float, default=0.1)
    parser.add_argument("--min-weight", type=float, default=0.1)
    parser.add_argument("--max-weight", type=float, default=0.4)
    parser.add_argument("--rf", type=float, default=0.02)
    args = parser.parse_args(argv)
    try:
        returns = load_daily_returns(args.returns)
        tables, meta = run_backtests(
            returns, args.train_ratio, args.lookback, args.step, args.min_weight,
            args.max_weight, args.rf, args.goal, args.var_method, args.var_level,
        )
        meta["input_path"] = str(args.returns.resolve())
        meta["input_sha256"] = hashlib.sha256(args.returns.read_bytes()).hexdigest()
        csv_dir = args.out_dir if args.out_dir is not None else DATA_DIR
        report_dir = args.out_dir if args.out_dir is not None else REPORT_DIR
        csv_dir.mkdir(parents=True, exist_ok=True)
        report_dir.mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            precision = "%.10f" if "daily" in name else "%.4f"
            table.to_csv(csv_dir / name, index=False, encoding="utf-8-sig",
                         date_format="%Y-%m-%d", float_format=precision, na_rep="")
        save_plots(tables, meta, report_dir)
        (report_dir / "backtest_run.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8",
        )
    except (ValueError, OSError) as error:
        parser.exit(1, f"Backtest failed: {error}\n")
    print(f"Train: {meta['train_start']} to {meta['train_end']} ({meta['train_rows']} days)")
    print(f"Test: {meta['test_start']} to {meta['test_end']} ({meta['test_rows']} days)")
    print(f"Candidates: {meta['candidates']} | missing returns: {meta['missing_returns']}")
    print("Selected:", ", ".join(f"{s} {w:.0%}" for s, w in meta["selected_weights"].items() if w))
    print(tables["backtest_portfolio_summary.csv"].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(tables["backtest_stock_summary.csv"].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("Saved 6 CSV files to:", csv_dir.resolve())
    print("Saved 2 PNG charts and backtest_run.json to:", report_dir.resolve())


if __name__ == "__main__":
    main()
