"""Monte Carlo VaR and CVaR of portfolios from the project's saved daily log returns.

Two simulation models, both multi-stock so correlation is kept:
  normal    : multivariate normal with the sample mean vector and covariance (Cholesky: L @ z + mean)
  bootstrap : whole historical days (all stocks on the same date) drawn with replacement

A multi-day horizon is simulated day by day and summed in log units (no sqrt(horizon) scaling).
VaR and CVaR are in log-return units; money lost = (1 - exp(-VaR)) x amount.
"""

# Monte Carlo VaR (ส่วน Simulation ของ Phase 2)
# - สุ่ม log return รายวันของหุ้นทุกตัวพร้อมกัน แล้วรวมเป็นพอร์ตด้วย portfolio_log_returns() เท่านั้น
# - ทบต้นข้ามวัน = ผลรวม log return; ตัวเลขที่เป็นเงิน = exp(...) - 1
# - ค่าเริ่มต้นประมาณ mean/covariance จากข้อมูลทั้งหมดใน daily_returns.csv (in-sample)

import argparse
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import (
    DATA_DIR, PROJECT_DIR, REPORT_DIR, growth_from_log, portable_path,
    portfolio_log_returns, stocks,
)
from historical_risk import historical_var, load_daily_returns
from parametric_var import parametric_var

SIM_METHODS = ("normal", "bootstrap")
COLORS = {"normal": "#257de0", "bootstrap": "#f47230"}  # categorical slot 1, 2 (validated palette)
INK, INK_SOFT = "#191919", "#666666"


def _clean_matrix(returns) -> np.ndarray:
    """Days x stocks float matrix with incomplete days dropped (a scenario needs every stock)."""
    values = np.asarray(returns, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2:
        raise ValueError("returns must be days x stocks.")
    values = values[~np.isnan(values).any(axis=1)]
    if not np.isfinite(values).all():
        raise ValueError("Returns must be finite decimal log returns.")
    return values


def _check_sizes(n_sims: int, horizon: int) -> None:
    if int(n_sims) != n_sims or n_sims < 1 or int(horizon) != horizon or horizon < 1:
        raise ValueError("n_sims and horizon must be positive integers.")


def simulate_normal(returns, n_sims: int, horizon: int, seed: int) -> np.ndarray:
    """Multivariate-normal daily log returns, shape (n_sims, horizon, n_stocks).

    Mean vector and covariance (ddof=1) come from the rows passed in (e.g. the
    train window). Each day is drawn independently as L @ z + mean, where L is the
    Cholesky factor of the covariance, so the cross-stock correlation is kept.
    """
    _check_sizes(n_sims, horizon)
    values = _clean_matrix(returns)
    if len(values) < 2:
        raise ValueError("Need at least two complete days to estimate a covariance.")
    mean = values.mean(axis=0)
    cov = np.atleast_2d(np.cov(values, rowvar=False, ddof=1))
    try:
        chol = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as error:
        raise ValueError("Covariance matrix is not positive definite.") from error
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((int(n_sims), int(horizon), values.shape[1]))
    return z @ chol.T + mean  # แถวละวัน: L @ z + mean


def simulate_bootstrap(returns, n_sims: int, horizon: int, seed: int) -> np.ndarray:
    """Whole historical days drawn with replacement, shape (n_sims, horizon, n_stocks).

    Every stock in a simulated day comes from the same real date, which keeps the
    correlation and the real (fat) tails.
    """
    _check_sizes(n_sims, horizon)
    values = _clean_matrix(returns)
    if len(values) == 0:
        raise ValueError("Bootstrap needs at least one complete day.")
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, len(values), size=(int(n_sims), int(horizon)))
    return values[rows]


def _check_weights(sim: np.ndarray, weights) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    if sim.ndim != 3 or w.ndim != 1 or len(w) != sim.shape[2]:
        raise ValueError("sim must be (n_sims, horizon, n_stocks) with one weight per stock.")
    if (w < 0).any() or not np.isclose(w.sum(), 1):
        raise ValueError("Weights must be nonnegative and sum to 1.")
    return w


def portfolio_cumulative(sim: np.ndarray, weights, rebalance: bool) -> np.ndarray:
    """Cumulative portfolio log return after each day, shape (n_sims, horizon).

    rebalance=True : daily portfolio log return from portfolio_log_returns(), summed over days.
    rebalance=False: buy and hold, as sharpe_search.hold: stock value = exp(cumsum),
                     wealth = weighted sum of stock values, cumulative log return = ln(wealth).
    """
    w = _check_weights(sim, weights)
    if rebalance:
        return np.cumsum(portfolio_log_returns(sim, w), axis=1)
    wealth = growth_from_log(sim, axis=1) @ w
    return np.log(wealth)


def portfolio_paths(sim: np.ndarray, weights, rebalance: bool) -> np.ndarray:
    """Cumulative portfolio log return on the last day of each path, shape (n_sims,)."""
    return portfolio_cumulative(sim, weights, rebalance)[:, -1]


def monte_carlo_var(port_total, confidence: float) -> tuple[float, float]:
    """(quantile, VaR) of simulated cumulative log returns; linear quantile as historical_var()."""
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1, exclusive.")
    values = np.asarray(port_total, dtype=float).ravel()
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Simulated returns must be finite and non-empty.")
    quantile = float(np.quantile(values, 1 - confidence, method="linear"))
    return quantile, -quantile


def monte_carlo_cvar(port_total, confidence: float) -> float:
    """CVaR (log units): minus the mean of simulated outcomes at or below the VaR quantile."""
    quantile = monte_carlo_var(port_total, confidence)[0]
    values = np.asarray(port_total, dtype=float).ravel()
    return -float(values[values <= quantile].mean())


def money_lost(var: float, amount: float) -> float:
    """Money lost at a log-unit VaR: (1 - e^(-VaR)) x amount."""
    return float(-np.expm1(-var) * amount)


# ---------------------------------------------------------------- main script

def load_portfolios(grid_top: Path, locked: Path) -> list[dict]:
    """Grid search rank 1 (daily rebalance), the 3 locked Sharpe portfolios (buy and hold), Equal_6."""
    portfolios = []
    top = pd.read_csv(grid_top, encoding="utf-8-sig")
    if top.empty:
        raise ValueError(f"{grid_top} has no rows.")
    portfolios.append({"name": "GridSearch_Top1", "group": top.loc[0, "Group"],
                       "weights": top.loc[0, stocks].to_numpy(dtype=float), "rebalance": True,
                       "source": grid_top.name})
    lock = pd.read_csv(locked, encoding="utf-8-sig").sort_values("Validation_Rank")
    for _, row in lock.iterrows():
        portfolios.append({"name": f"Sharpe_Rank{int(row['Validation_Rank'])}", "group": row["Group"],
                           "weights": row[stocks].to_numpy(dtype=float) / 100, "rebalance": False,
                           "source": locked.name})
    portfolios.append({"name": "Equal_6", "group": "+".join(stocks),
                       "weights": np.full(len(stocks), 1 / len(stocks)), "rebalance": True,
                       "source": "benchmark"})
    for p in portfolios:
        if (p["weights"] < 0).any() or not np.isclose(p["weights"].sum(), 1):
            raise ValueError(f"Weights of {p['name']} must be nonnegative and sum to 1.")
    return portfolios


def run(returns: pd.DataFrame, portfolios, methods, horizons, confidences, n_sims, seed, amount):
    """Simulate once per method for the longest horizon; shorter horizons use the first days of each path."""
    longest = max(horizons)
    simulate = {"normal": simulate_normal, "bootstrap": simulate_bootstrap}
    rows, cumulative = [], {}
    for method in methods:
        sim = simulate[method](returns[stocks], n_sims, longest, seed)
        for p in portfolios:
            cum = portfolio_cumulative(sim, p["weights"], p["rebalance"])
            cumulative[(p["name"], method)] = cum
            for h in horizons:
                total = cum[:, h - 1]
                for c in confidences:
                    var = monte_carlo_var(total, c)[1]
                    cvar = monte_carlo_cvar(total, c)
                    rows.append({
                        "Portfolio": p["name"], "Group": p["group"],
                        "Rebalance": "daily" if p["rebalance"] else "buy_and_hold",
                        "Method": method, "Horizon_Days": h, "Confidence_Pct": c * 100,
                        "VaR_Log_Pct": var * 100, "CVaR_Log_Pct": cvar * 100,
                        "VaR_Loss_Amount": money_lost(var, amount),
                        "CVaR_Loss_Amount": money_lost(cvar, amount),
                        "Amount": amount, "Simulations": n_sims, "Seed": seed,
                    })
    return pd.DataFrame(rows), cumulative


def compare_one_day(returns: pd.DataFrame, portfolios, table: pd.DataFrame, confidences) -> pd.DataFrame:
    """Horizon 1: Historical / Parametric on the real daily portfolio series vs both Monte Carlo models.

    For one day, buy and hold and daily rebalance start from the same weights, so the
    real series is portfolio_log_returns() on all days for every portfolio.
    """
    complete = returns[stocks].dropna()
    one_day = table[table["Horizon_Days"] == 1].set_index(["Portfolio", "Method", "Confidence_Pct"])
    rows = []
    for p in portfolios:
        series = portfolio_log_returns(complete, p["weights"])
        row = {"Portfolio": p["name"], "Group": p["group"]}
        row.update({s: p["weights"][i] * 100 for i, s in enumerate(stocks)})
        for c in confidences:
            pct = f"{c * 100:g}"
            row[f"Hist_{pct}"] = historical_var(series, c)[1] * 100
            row[f"Param_{pct}"] = parametric_var(series, c)[1] * 100
            for method, label in (("normal", "MC_Normal"), ("bootstrap", "MC_Bootstrap")):
                key = (p["name"], method, c * 100)
                row[f"{label}_{pct}"] = one_day.loc[key, "VaR_Log_Pct"] if key in one_day.index else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def save_plots(cumulative, table, portfolios, methods, horizon, amount, report_dir: Path, seed: int):
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".cache" / "matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"axes.edgecolor": INK_SOFT, "axes.labelcolor": INK_SOFT, "xtick.color": INK_SOFT,
                         "ytick.color": INK_SOFT, "text.color": INK, "axes.titlecolor": INK,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
    names = [p["name"] for p in portfolios]
    days = np.arange(horizon + 1)
    paths_out = report_dir / "monte_carlo_paths.png"
    dist_out = report_dir / "monte_carlo_distribution.png"

    # 1) เส้นมูลค่าพอร์ตตัวอย่าง 200 เส้น + percentile 5/50/95
    fig, axes = plt.subplots(len(methods), len(names), figsize=(4 * len(names), 3.6 * len(methods)),
                             sharex=True, sharey=True, squeeze=False)
    for i, method in enumerate(methods):
        for j, name in enumerate(names):
            ax = axes[i, j]
            cum = cumulative[(name, method)][:, :horizon]
            value = amount * np.exp(np.hstack([np.zeros((len(cum), 1)), cum]))
            ax.plot(days, value[:200].T, color=COLORS[method], linewidth=0.5, alpha=0.18)
            low, mid, high = np.percentile(value, [5, 50, 95], axis=0)
            ax.plot(days, mid, color=INK, linewidth=2)
            ax.plot(days, low, color=INK, linewidth=2, linestyle="--")
            ax.plot(days, high, color=INK, linewidth=2, linestyle=":")
            ax.set_title(f"{name} | {method}", fontsize=10)
            if i == len(methods) - 1:
                ax.set_xlabel("trading day")
            if j == 0:
                ax.set_ylabel("portfolio value")
            ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    handles = [Line2D([], [], color=COLORS[m], linewidth=1.5, label=f"sample paths ({m}, 200)") for m in methods]
    handles += [Line2D([], [], color=INK, linewidth=2, linestyle=s, label=l)
                for s, l in (("--", "5th percentile"), ("-", "median"), (":", "95th percentile"))]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    fig.suptitle(f"Simulated portfolio value over {horizon} trading days "
                 f"(start {amount:,.0f}; simulated, seed {seed})")
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(paths_out, dpi=160)
    plt.close(fig)

    # 2) histogram ของผลตอบแทนสะสม + เส้น VaR 95%/99% ของแต่ละวิธี
    level_style = {95.0: "--", 99.0: ":"}
    fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 4), sharey=True, squeeze=False)
    sub = table[table["Horizon_Days"] == horizon]
    for ax, name in zip(axes[0], names):
        bins = np.linspace(*np.percentile(np.concatenate(
            [cumulative[(name, m)][:, horizon - 1] for m in methods]) * 100, [0.05, 99.95]), 60)
        for method in methods:
            total = cumulative[(name, method)][:, horizon - 1] * 100
            if method == "normal":  # normal เป็นแท่งทึบ bootstrap เป็นเส้นขอบ เพื่อไม่ให้สีปนกันตรงที่ซ้อน
                ax.hist(total, bins=bins, color=COLORS[method], alpha=0.35, label=method)
            else:
                ax.hist(total, bins=bins, color=COLORS[method], histtype="step", linewidth=1.5, label=method)
            for _, r in sub[(sub["Portfolio"] == name) & (sub["Method"] == method)].iterrows():
                ax.axvline(-r["VaR_Log_Pct"], color=COLORS[method], linewidth=2,
                           linestyle=level_style.get(r["Confidence_Pct"], "-."))
        ax.set_title(name, fontsize=10)
        ax.set_xlabel(f"{horizon}-day cumulative log return (%)")
    axes[0, 0].set_ylabel("simulated paths")
    handles = [Line2D([], [], color=COLORS[m], linewidth=6 if m == "normal" else 1.5,
                      alpha=0.35 if m == "normal" else 1, label=m) for m in methods]
    handles += [Line2D([], [], color=INK_SOFT, linewidth=2, linestyle=s, label=f"-VaR {lv:g}%")
                for lv, s in level_style.items() if lv in set(sub["Confidence_Pct"])]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    fig.suptitle(f"Distribution of simulated {horizon}-day returns with VaR lines (seed {seed})")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(dist_out, dpi=160)
    plt.close(fig)
    return paths_out, dist_out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--returns", type=Path, default=DATA_DIR / "daily_returns.csv")
    parser.add_argument("--grid-top", type=Path, default=DATA_DIR / "grid_search_top.csv")
    parser.add_argument("--locked", type=Path, default=DATA_DIR / "sharpe_locked_portfolio.csv")
    parser.add_argument("--sims", type=int, default=10000)
    parser.add_argument("--horizons", nargs="+", type=int, default=[1, 10, 21])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confidences", nargs="+", type=float, default=[0.95, 0.99])
    parser.add_argument("--amount", type=float, default=100000, help="money invested (baht)")
    parser.add_argument("--method", choices=SIM_METHODS + ("both",), default="both")
    args = parser.parse_args()
    if args.sims < 1 or min(args.horizons) < 1 or not all(0 < c < 1 for c in args.confidences):
        parser.error("--sims and --horizons must be positive; --confidences must be between 0 and 1.")
    if 1 not in args.horizons:
        parser.error("--horizons must include 1 for monte_carlo_compare.csv.")
    horizons = sorted(set(args.horizons))
    methods = list(SIM_METHODS) if args.method == "both" else [args.method]

    try:
        returns = load_daily_returns(args.returns)
        portfolios = load_portfolios(args.grid_top, args.locked)
        table, cumulative = run(returns, portfolios, methods, horizons, args.confidences,
                                args.sims, args.seed, args.amount)
        compare = compare_one_day(returns, portfolios, table, args.confidences)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        var_path, compare_path = DATA_DIR / "monte_carlo_var.csv", DATA_DIR / "monte_carlo_compare.csv"
        table.to_csv(var_path, index=False, encoding="utf-8-sig", float_format="%.4f")
        compare.to_csv(compare_path, index=False, encoding="utf-8-sig", float_format="%.4f")
        plot_horizon = 21 if 21 in horizons else horizons[-1]
        paths_png, dist_png = save_plots(cumulative, table, portfolios, methods, plot_horizon,
                                         args.amount, REPORT_DIR, args.seed)
        complete = returns[stocks].dropna()
        meta = {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "methods": methods, "simulations": args.sims, "seed": args.seed, "horizons": horizons,
            "confidences": args.confidences, "amount": args.amount, "plot_horizon": plot_horizon,
            "estimation_window": {"start": f"{complete.index[0]:%Y-%m-%d}", "end": f"{complete.index[-1]:%Y-%m-%d}",
                                  "days": len(complete), "in_sample": True},
            "assumptions": [
                "normal: mean vector and covariance (ddof=1) of daily log returns, Cholesky L @ z + mean, days independent",
                "bootstrap: whole days (all stocks same date) drawn with replacement",
                "multi-day horizon = sum of daily log returns; longest horizon simulated once, shorter horizons use its first days",
                "the same simulated stock paths are applied to every portfolio",
                "rebalance daily: portfolio_log_returns each day; buy and hold: ln(sum w * exp(cumsum r))",
                "VaR/CVaR in log units; loss amount = (1 - exp(-VaR)) * amount",
                "compare file: Historical/Parametric on the real daily portfolio series from portfolio_log_returns",
            ],
            "portfolios": [{"name": p["name"], "group": p["group"], "source": p["source"],
                            "rebalance": "daily" if p["rebalance"] else "buy_and_hold",
                            "weights_pct": {s: round(float(w) * 100, 6) for s, w in zip(stocks, p["weights"])}}
                           for p in portfolios],
            "inputs": {path.name: {"path": portable_path(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                       for path in (args.returns, args.grid_top, args.locked)},
            "outputs": [portable_path(x) for x in (var_path, compare_path, paths_png, dist_png)],
        }
        (REPORT_DIR / "monte_carlo_run.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Monte Carlo VaR failed: {error}\n")

    print(f"Estimation window (in-sample): {meta['estimation_window']['start']} to "
          f"{meta['estimation_window']['end']} ({len(complete)} days)")
    print(f"Methods: {', '.join(methods)} | simulations: {args.sims} | seed: {args.seed} | horizons: {horizons}")
    shown = table.drop(columns=["Group", "Amount", "Simulations", "Seed"])
    print(shown.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
    print("\nHorizon 1 day, VaR (log %):")
    print(compare.drop(columns=["Group"] + stocks).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    for path in (var_path, compare_path, paths_png, dist_png, REPORT_DIR / "monte_carlo_run.json"):
        print("Saved:", path)


if __name__ == "__main__":
    main()
