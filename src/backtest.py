"""Backtest portfolios (locked by sharpe_search.py, or grid-selected on train) and rolling stock VaR."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import (
    DATA_DIR, PROJECT_DIR, REPORT_DIR, groups, growth_from_log, log_to_simple,
    portable_path, simple_to_log, stocks,
)
from export_dashboard_data import search
from grid_search import GOALS, weight_grid
from historical_risk import load_daily_returns
from var_methods import METHODS, var_by_method

LEVELS = (0.95, 0.99)
STOCK_METHODS = ("historical", "parametric")
FEATURE_DIR = PROJECT_DIR / "feature"


def find_default_spy_file() -> Path | None:
    """Locate the Investing.com SPY CSV in feature/ when exactly one match exists."""
    if not FEATURE_DIR.exists():
        return None
    hits = sorted(p for p in FEATURE_DIR.glob("*.csv") if "SPY" in p.name and "ml_features" not in p.name)
    return hits[0] if len(hits) == 1 else None


def load_spy_returns(path: Path) -> pd.Series:
    """Load daily SPY log returns from an Investing.com price CSV or a Date/SPY CSV.

    Investing.com price exports are filtered to NYSE (XNYS) trading sessions so
    weekend/holiday rows cannot distort daily log returns.
    """
    raw = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    if raw.empty:
        raise ValueError(f"{path} is empty.")
    if "Date" in raw.columns and "SPY_Return" in raw.columns:
        dates = pd.to_datetime(raw["Date"], format="%Y-%m-%d", errors="coerce")
        if dates.isna().any():
            raise ValueError(f"Invalid dates in {path}.")
        values = pd.to_numeric(raw["SPY_Return"], errors="coerce")
        series = pd.Series(values.to_numpy(dtype=float), index=pd.DatetimeIndex(dates, name="Date"), name="SPY")
        return series[~series.index.duplicated()].sort_index()

    # Investing.com format: col 0 = MM/DD/YYYY date, col 1 = close price (with optional commas)
    dates = pd.to_datetime(raw.iloc[:, 0], format="%m/%d/%Y", errors="coerce")
    if dates.isna().any():
        raise ValueError(f"Could not parse dates in {path} (expected MM/DD/YYYY or Date/SPY_Return).")
    close_text = raw.iloc[:, 1].astype(str).str.replace(",", "", regex=False).str.strip()
    close = pd.to_numeric(close_text, errors="coerce")
    prices = pd.Series(close.to_numpy(dtype=float), index=pd.DatetimeIndex(dates, name="Date"), name="SPY")
    prices = prices[~prices.index.duplicated()].sort_index().dropna()
    if (prices <= 0).any() or len(prices) < 2:
        raise ValueError(f"Invalid or insufficient SPY prices in {path}.")
    import exchange_calendars as xcals
    sessions = pd.DatetimeIndex(xcals.get_calendar("XNYS").sessions_in_range(prices.index.min(), prices.index.max()))
    if sessions.tz is not None:
        sessions = sessions.tz_localize(None)
    prices = prices.loc[prices.index.isin(sessions)]
    return np.log(prices / prices.shift(1)).dropna()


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


HOLDINGS = ("rebalance", "buy_and_hold")


def _active_weights(weights):
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (len(stocks),) or not np.isfinite(weights).all():
        raise ValueError("Need six finite portfolio weights.")
    if (weights < 0).any() or not np.isclose(weights.sum(), 1):
        raise ValueError("Portfolio weights must be nonnegative and sum to 1.")
    active = weights > 0
    return np.asarray(stocks)[active].tolist(), weights[active]


def portfolio_returns(returns, weights):
    """Daily portfolio log return ln(1 + sum w_i (e^r_i - 1)) at constant target weights.

    Constant target weights imply daily rebalancing; unused stocks may be missing.
    A missing return of any used stock makes that day NaN (min_count).
    """
    columns, active = _active_weights(weights)
    simple = log_to_simple(returns[columns]).mul(active).sum(axis=1, min_count=len(columns))
    return simple_to_log(simple)


def held_returns(returns, weights):
    """Buy and hold from the first row: fixed shares, weights drift, no rebalancing.

    Same formula as sharpe_search.hold: stock value = exp(cumsum(r)),
    wealth = sum w_i x stock value, daily log return = ln(wealth_t / wealth_t-1).
    A missing return of a used stock breaks the path from that day on.
    """
    columns, active = _active_weights(weights)
    wealth = growth_from_log(returns[columns]).mul(active).sum(axis=1, min_count=len(columns))
    return np.log(wealth / wealth.shift(1, fill_value=1.0))


def load_locked_portfolios(path):
    """Read sharpe_locked_portfolio.csv (weights in percent) without re-selecting anything.

    Each locked portfolio is paired with an equal-weight benchmark of its own stocks,
    as in the Final Test of sharpe_search.py; Equal_6 is added once at the end.
    """
    table = pd.read_csv(path, encoding="utf-8-sig")
    missing = [column for column in stocks if column not in table.columns]
    if missing or table.empty:
        raise ValueError(f"{path} needs one row per portfolio and columns {', '.join(stocks)}.")
    allocations = {}
    for position, row in table.reset_index(drop=True).iterrows():
        rank = int(row["Validation_Rank"]) if "Validation_Rank" in table.columns else position + 1
        weights = row[stocks].to_numpy(dtype=float) / 100
        _active_weights(weights)
        held = weights > 0
        allocations[f"Sharpe_Rank{rank}"] = weights
        allocations[f"Equal_{held.sum()}_Rank{rank}"] = np.where(held, 1 / held.sum(), 0.0)
    if len(allocations) != 2 * len(table):
        raise ValueError(f"{path} has duplicate Validation_Rank values.")
    return allocations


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


def portfolio_backtest(train, test, allocations, rf, method, holding="rebalance"):
    """Fix weights and VaR using train only, then score each dated test return.

    VaR history always uses train returns at the starting (target) weights, because
    that is the portfolio held on the first test day, whatever the holding rule.
    """
    if holding not in HOLDINGS:
        raise ValueError(f"holding must be one of {', '.join(HOLDINGS)}.")
    daily_frames, summaries = [], []
    for name, weights in allocations.items():
        history = portfolio_returns(train, weights).dropna()
        if len(history) < 2:
            raise ValueError(f"{name} needs at least two complete training returns.")
        actual = (held_returns if holding == "buy_and_hold" else portfolio_returns)(test, weights)
        equity, drawdown = equity_and_drawdown(actual)
        complete = bool(actual.notna().all())
        observed = actual.dropna()
        daily_vol = observed.std(ddof=1)
        vol = daily_vol * np.sqrt(252)
        annual_return = observed.mean() * 252
        frame = pd.DataFrame({
            "Date": test.index, "Portfolio": name, "Return": actual.to_numpy(),
            "Return_Pct": actual.to_numpy() * 100, "Value_Index": equity.to_numpy(),
            "Drawdown_Pct": drawdown.to_numpy() * 100,
        })
        row = {
            "Portfolio": name, "Holding": holding,
            "Test_Start": test.index[0], "Test_End": test.index[-1],
            "Test_Days": len(test), "Valid_Days": len(observed),
            "Missing_Days": int(actual.isna().sum()), "Equity_Complete": complete,
            "Total_Return_Pct": np.expm1(actual.sum()) * 100 if complete else np.nan,
            "Annual_Return_Pct": annual_return * 100, "Annual_Vol_Pct": vol * 100,
            "Sharpe": (annual_return - rf) / vol if vol > 0 else np.nan,
            # Same definition as sharpe_search.py: daily mean / std, rf = 0, not annualized.
            "Daily_Sharpe": observed.mean() / daily_vol if daily_vol > 0 else np.nan,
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


def benchmark_backtest(train_index, test_index, benchmarks, rf, method):
    """Score external benchmark log-return series (e.g., SPY) on the same train/test dates."""
    daily_frames, summaries = [], []
    for name, series in benchmarks.items():
        history = series.reindex(train_index).dropna()
        if len(history) < 2:
            raise ValueError(f"Benchmark {name} needs at least two training returns.")
        actual = series.reindex(test_index)
        observed = actual.dropna()
        if len(observed) < 2:
            raise ValueError(f"Benchmark {name} needs at least two test returns.")
        equity, drawdown = equity_and_drawdown(actual)
        complete = bool(actual.notna().all())
        # Contiguous prefix from test start (e.g., SPY ending 1 day earlier) keeps exact prefix total return/DD.
        contiguous_prefix = bool(actual.iloc[:len(observed)].notna().all())
        daily_vol = observed.std(ddof=1)
        vol = daily_vol * np.sqrt(252)
        annual_return = observed.mean() * 252
        frame = pd.DataFrame({
            "Date": test_index, "Portfolio": name, "Return": actual.to_numpy(),
            "Return_Pct": actual.to_numpy() * 100, "Value_Index": equity.to_numpy(),
            "Drawdown_Pct": drawdown.to_numpy() * 100,
        })
        row = {
            "Portfolio": name, "Holding": "benchmark",
            "Test_Start": observed.index[0], "Test_End": observed.index[-1],
            "Test_Days": len(test_index), "Valid_Days": len(observed),
            "Missing_Days": int(actual.isna().sum()), "Equity_Complete": complete,
            "Total_Return_Pct": np.expm1(observed.sum()) * 100 if contiguous_prefix else np.nan,
            "Annual_Return_Pct": annual_return * 100, "Annual_Vol_Pct": vol * 100,
            "Sharpe": (annual_return - rf) / vol if vol > 0 else np.nan,
            "Daily_Sharpe": observed.mean() / daily_vol if daily_vol > 0 else np.nan,
            "Max_Drawdown_Pct": float(np.nanmin(drawdown.to_numpy())) * 100 if contiguous_prefix else np.nan,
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
                  goal="sharpe", var_method="historical", var_level=0.95,
                  locked=None, holding=None, expected_test_start=None,
                  benchmarks=None):
    """Backtest on the last (1 - train_ratio) of rows.

    locked=None: select one portfolio by grid search on train (daily rebalance by default).
    locked=dict: backtest portfolios already locked elsewhere (sharpe_search.py), with no
    selection here; buy and hold by default to match its Final Test.
    """
    train, test = split_returns(returns, train_ratio)
    if goal not in GOALS or var_method not in METHODS or not 0 < var_level < 1:
        raise ValueError("Invalid selection goal, VaR method, or confidence.")
    if not np.isfinite(rf):
        raise ValueError("rf must be finite.")
    if not isinstance(lookback, int) or not 2 <= lookback <= len(train):
        raise ValueError("lookback must be an integer >= 2 and no longer than train.")
    if expected_test_start is not None and test.index[0] != pd.Timestamp(expected_test_start):
        raise ValueError(
            f"Test starts {test.index[0].date()}, but the locked portfolios' Final Test starts "
            f"{pd.Timestamp(expected_test_start).date()}; the periods must match.")
    if holding is None:
        holding = "rebalance" if locked is None else "buy_and_hold"
    if locked is None:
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
        allocations = {"Selected": best[stocks].to_numpy(dtype=float)}
        selection = {
            "selection": "grid search on train",
            "selection_goal": goal, "selection_var_level": var_level,
            "weight_step": step, "min_weight": min_weight, "max_weight": max_weight,
            "groups": len(groups), "candidates": len(results),
            "grid_complete_train_rows": len(complete_train),
            "selected_group": best["Group"], "selected_train_score": float(best[column]),
        }
    else:
        allocations = {name: np.asarray(w, dtype=float) for name, w in locked.items()}
        selection = {"selection": "locked before Final Test by sharpe_search.py; not re-selected"}
    allocations["Equal_6"] = np.full(len(stocks), 1 / len(stocks))
    stock_daily, stock_summary = rolling_stock_var(returns, len(train), lookback)
    portfolio_daily, portfolio_summary = portfolio_backtest(
        train, test, allocations, rf, var_method, holding)
    if benchmarks:
        bench_daily, bench_summary = benchmark_backtest(
            train.index, test.index, benchmarks, rf, var_method)
        portfolio_daily = pd.concat([portfolio_daily, bench_daily], ignore_index=True)
        portfolio_summary = pd.concat([portfolio_summary, bench_summary], ignore_index=True)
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
        "train_rows": len(train), "test_rows": len(test), "missing_returns": len(missing),
        "train_ratio": train_ratio, "stock_lookback_rows": lookback,
        "stock_var_methods": list(STOCK_METHODS), "confidence_levels": list(LEVELS),
        **selection,
        "portfolio_var_method": var_method,
        "portfolio_var_forecast": "fixed from train returns at the starting weights",
        "annual_risk_free_rate": rf, "annualization_days": 252,
        "weights": {name: dict(zip(stocks, w.tolist())) for name, w in allocations.items()},
        "holding": holding,
        "rebalancing": ("daily to fixed target weights" if holding == "rebalance"
                        else "none: buy and hold from the first test day, weights drift"),
        "costs_and_slippage": "excluded",
        "notes": [
            "Train/test split is on original dates; portfolio weights use no test data.",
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


INK, INK_SOFT, GRID = "#191919", "#666666", "#e6e6e6"
PORTFOLIO_COLOR, BENCH_COLOR, CONTEXT_COLOR = "#257de0", "#f47230", "#9c9c9c"
SPY_COLOR = "#0f766e"


def _panels(names):
    """One panel per locked portfolio with its own Equal_N; otherwise one panel for all."""
    ranked = [n for n in names if n.startswith("Sharpe_Rank")]
    if ranked:
        return [(n, [n] + [b for b in names if b.startswith("Equal_") and b.endswith("_Rank" + n.rsplit("_Rank", 1)[1])])
                for n in ranked]
    main = [n for n in names if n not in ("Equal_6", "SPY")]
    return [(main[0], main)]


def _end_labels(ax, points, fmt, min_gap):
    """Label each line end in text ink; nudge labels apart so they never overlap."""
    placed = []
    for y, text in sorted(points, key=lambda p: p[0]):
        y_text = max(y, placed[-1] + min_gap) if placed else y
        placed.append(y_text)
        ax.annotate(fmt(text), xy=(1, y_text), xycoords=("axes fraction", "data"),
                    xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=9, color=INK)


def plot_portfolio_backtest(plt, tables, meta, path):
    """Small multiples: value (top) and drawdown (bottom) for each locked portfolio.

    Each panel shows the portfolio (solid blue), its own equal-weight benchmark
    (dashed orange) and Equal_6 as thin grey context, with final values labelled.
    """
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter
    import matplotlib.dates as mdates

    daily = tables["backtest_portfolio_daily.csv"]
    summary = tables["backtest_portfolio_summary.csv"].set_index("Portfolio")
    names = list(dict.fromkeys(daily["Portfolio"]))
    panels = _panels(names)
    start = pd.Timestamp(meta["train_end"])
    series = {}
    for name, frame in daily.groupby("Portfolio", sort=False):
        dates = [start] + frame["Date"].tolist()
        series[name] = (dates, [100.] + (frame["Value_Index"] * 100).tolist(),
                        [0.] + frame["Drawdown_Pct"].tolist())

    def style(name, members):
        if name == "Equal_6":
            return {"color": CONTEXT_COLOR, "linewidth": 1.0, "linestyle": "-", "zorder": 1}
        if name == "SPY":
            return {"color": SPY_COLOR, "linewidth": 1.5, "linestyle": (0, (5, 1.5, 1.2, 1.5)), "zorder": 2.5}
        if name.startswith("Equal_"):
            return {"color": BENCH_COLOR, "linewidth": 1.6, "linestyle": (0, (4, 2)), "zorder": 2}
        if len(members) > 2:  # grid mode fallback: several portfolios in one panel
            return {"color": f"C{members.index(name)}", "linewidth": 2.0, "zorder": 3}
        return {"color": PORTFOLIO_COLOR, "linewidth": 2.0, "linestyle": "-", "zorder": 3}

    plt.rcParams.update({"axes.edgecolor": INK_SOFT, "axes.labelcolor": INK_SOFT,
                         "xtick.color": INK_SOFT, "ytick.color": INK_SOFT, "text.color": INK})
    fig, axes = plt.subplots(2, len(panels), figsize=(6.0 * len(panels) + 1.6, 7.6),
                             sharex=True, sharey="row", squeeze=False,
                             gridspec_kw={"height_ratios": [2.2, 1]})
    for col, (main, members) in enumerate(panels):
        top, bottom = axes[0, col], axes[1, col]
        extras = [c for c in ("SPY", "Equal_6") if c in series and c not in members]
        shown = members + extras
        ends = []
        for name in shown:
            dates, value, drawdown = series[name]
            top.plot(dates, value, **style(name, members))
            bottom.plot(dates, drawdown, **style(name, members))
            total = summary.loc[name, "Total_Return_Pct"]
            valid_idx = [i for i, v in enumerate(value) if np.isfinite(v)]
            if (name != "Equal_6" or len(members) == 1) and valid_idx and np.isfinite(total):
                last_i = valid_idx[-1]
                # Colored end dot carries identity; the label beside it stays in text ink.
                top.plot(dates[last_i], value[last_i], "o", color=style(name, members)["color"], markersize=5,
                         markeredgecolor="white", markeredgewidth=1.2, zorder=5)
                short = "Locked" if name == main and len(members) <= 2 else name.split("_Rank")[0]
                ends.append((value[last_i], f"{short} {total:+.1f}%"))
        _end_labels(top, ends, str, min_gap=2.8)

        # Max drawdown of every line in the panel: a colored dot where it happens, and the
        # values side by side in a small key (no point labels, so nothing can collide).
        key = []
        for order, name in enumerate(shown):
            dates, _, drawdown = series[name]
            dd_arr = np.asarray(drawdown, dtype=float)
            if not np.isfinite(dd_arr).any():
                continue
            low = int(np.nanargmin(dd_arr))
            color = style(name, members)["color"]
            # The locked portfolio's dot sits on top when dots coincide.
            bottom.plot(dates[low], drawdown[low], "o", color=color, markersize=5.5,
                        markeredgecolor="white", markeredgewidth=1.2, zorder=8 - order)
            short = "Locked" if name == main and len(members) <= 2 else name.split("_Rank")[0]
            key.append(Line2D([], [], color=color, marker="o", linestyle="none", markersize=5.5,
                              label=f"{short} {drawdown[low]:.1f}%"))
        bottom.legend(handles=key, title="Max DD", loc="lower left", fontsize=8, title_fontsize=8,
                      frameon=True, framealpha=0.9, edgecolor="none", handletextpad=0.3,
                      borderpad=0.4, labelspacing=0.25, alignment="left", labelcolor=INK)

        weights = meta["weights"][main]
        label = ", ".join(f"{s} {w:.0%}" for s, w in weights.items() if w > 0)
        row = summary.loc[main]
        top.set_title(f"{main}\n{label}", fontsize=10.5, color=INK, loc="left")
        top.text(0.02, 0.97,
                 f"Sharpe {row['Sharpe']:.2f} | VaR 95% breaches {int(row['Breaches_95'])} "
                 f"(expected {row['Expected_Breaches_95']:.1f})",
                 transform=top.transAxes, va="top", fontsize=8.5, color=INK_SOFT)
        for ax in (top, bottom):
            ax.grid(color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        top.axhline(100, color=INK_SOFT, linewidth=0.6)
        bottom.axhline(0, color=INK_SOFT, linewidth=0.6)
        bottom.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        bottom.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
        bottom.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=(4, 10)))
        bottom.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        bottom.tick_params(axis="x", labelrotation=0, labelsize=8.5)
    axes[0, 0].set_ylabel("Value (start = 100)")
    axes[1, 0].set_ylabel("Drawdown")
    low_limit = min(float(np.nanmin(s[2])) for s in series.values() if np.isfinite(s[2]).any())
    axes[1, 0].set_ylim(low_limit * 1.45, 1)

    benchmark = next((n for n in names if n.startswith("Equal_") and n != "Equal_6"), None)
    handles = []
    if len(panels[0][1]) <= 2:
        handles.append(Line2D([], [], color=PORTFOLIO_COLOR, linewidth=2, label="Locked portfolio"))
    if benchmark:
        n = benchmark.split("_")[1]
        handles.append(Line2D([], [], color=BENCH_COLOR, linewidth=1.6, linestyle=(0, (4, 2)),
                              label=f"Equal_{n}: same {n} stocks, {100 / int(n):g}% each"))
    if "SPY" in series:
        spy_end = pd.Timestamp(summary.loc["SPY", "Test_End"]).strftime("%Y-%m-%d")
        spy_note = (f"SPY: S&P 500 ETF (to {spy_end}, price return)"
                    if spy_end != meta["test_end"] else "SPY: S&P 500 ETF (market benchmark)")
        handles.append(Line2D([], [], color=SPY_COLOR, linewidth=1.5, linestyle=(0, (5, 1.5, 1.2, 1.5)),
                              label=spy_note))
    if "Equal_6" in series:
        handles.append(Line2D([], [], color=CONTEXT_COLOR, linewidth=1.0, label="Equal_6: all 6 stocks (context)"))
    holding = "daily rebalance" if meta["holding"] == "rebalance" else "buy and hold"
    fig.suptitle(f"Out-of-sample backtest: {meta['test_start']} to {meta['test_end']} "
                 f"({meta['test_rows']} trading days) | {holding} | before costs",
                 fontsize=12.5, color=INK, x=0.01, ha="left")
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=len(handles),
               frameon=False, fontsize=9.5)
    fig.text(0.01, 0.005, "Labels at line ends = total return over the test period. "
             "Dots in the drawdown panels mark each line's deepest fall (Max DD).", fontsize=8.5, color=INK_SOFT)
    fig.tight_layout(rect=(0, 0.02, 0.95, 0.935), w_pad=4)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    plt.rcdefaults()


def save_plots(tables, meta, out_dir):
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".cache" / "matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plot_portfolio_backtest(plt, tables, meta, out_dir / "backtest_portfolio.png")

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
    parser.add_argument("--portfolio-file", type=Path,
                        help="Backtest portfolios locked by sharpe_search.py (e.g. "
                             "data/sharpe_locked_portfolio.csv) instead of selecting one by grid search.")
    parser.add_argument("--holding", choices=HOLDINGS,
                        help="Default: buy_and_hold with --portfolio-file, otherwise rebalance.")
    parser.add_argument("--spy-file", type=Path,
                        help="Optional SPY CSV (Investing.com or Date/SPY_Return) to include as market benchmark. "
                             "Auto-loaded from feature/*SPY*.csv when running on default data/daily_returns.csv.")
    parser.add_argument("--no-spy", action="store_true",
                        help="Disable auto-loading the SPY market benchmark.")
    args = parser.parse_args(argv)
    try:
        returns = load_daily_returns(args.returns)
        locked = expected_start = None
        if args.portfolio_file is not None:
            locked = load_locked_portfolios(args.portfolio_file)
            splits = args.portfolio_file.parent / "sharpe_splits.csv"
            if splits.exists():
                table = pd.read_csv(splits, encoding="utf-8-sig")
                expected_start = table.loc[table["Split"] == "Final Test", "Start"].iloc[0]
        spy_path = None
        if not args.no_spy:
            if args.spy_file is not None:
                spy_path = args.spy_file
            elif args.returns.resolve() == (DATA_DIR / "daily_returns.csv").resolve():
                spy_path = find_default_spy_file()
        benchmarks = {"SPY": load_spy_returns(spy_path)} if spy_path is not None else None
        tables, meta = run_backtests(
            returns, args.train_ratio, args.lookback, args.step, args.min_weight,
            args.max_weight, args.rf, args.goal, args.var_method, args.var_level,
            locked, args.holding, expected_start, benchmarks=benchmarks,
        )
        meta["input_path"] = portable_path(args.returns)
        meta["input_sha256"] = hashlib.sha256(args.returns.read_bytes()).hexdigest()
        if args.portfolio_file is not None:
            meta["portfolio_file"] = portable_path(args.portfolio_file)
            meta["portfolio_file_sha256"] = hashlib.sha256(args.portfolio_file.read_bytes()).hexdigest()
            meta["final_test_start_checked"] = expected_start is not None
        if spy_path is not None:
            meta["spy_benchmark_file"] = portable_path(spy_path)
            meta["spy_benchmark_sha256"] = hashlib.sha256(spy_path.read_bytes()).hexdigest()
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
    if "candidates" in meta:
        print(f"Candidates: {meta['candidates']}")
    print(f"Missing returns: {meta['missing_returns']}")
    print(f"Portfolios: {meta['selection']} | holding: {meta['holding']}")
    for name, weights in meta["weights"].items():
        print(f"  {name}:", ", ".join(f"{s} {w:.1%}" for s, w in weights.items() if w))
    print(tables["backtest_portfolio_summary.csv"].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(tables["backtest_stock_summary.csv"].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("Saved 6 CSV files to:", csv_dir.resolve())
    print("Saved 2 PNG charts and backtest_run.json to:", report_dir.resolve())


if __name__ == "__main__":
    main()
