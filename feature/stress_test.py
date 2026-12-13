"""Stress test of the selected portfolios: historical crisis windows, stressed Monte Carlo, interest-rate shock.

Three parts, all in log-return units like the rest of the project (money = (e^r - 1) x amount):
  A. Historical scenarios : replay real crisis windows (2022 rate hikes, April 2025 tariff shock,
                            each portfolio's worst 21 trading days) on today's weights.
  B. Stressed Monte Carlo : 21-day VaR/CVaR when the inputs are pushed to crisis levels
                            (bootstrap from 2022 only, bootstrap from high-VIX days,
                            normal with volatility x1.5 and correlations 0.8).
  C. Rate shock           : sensitivity (beta) of each stock to daily changes in the US 10-year yield,
                            then an instant +1 / +2 percentage-point shock.
"""

# Stress test (ส่วน Simulation ของ Phase 2)
# - VaR บอก "วันแย่ปกติ" ส่วน stress test ถามว่า "ถ้าเกิดเหตุการณ์แย่จริง ๆ พอร์ตจะเสียเท่าไร"
# - ใช้ฟังก์ชันจำลองชุดเดียวกับ monte_carlo.py เพื่อให้เทียบกันได้

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import DATA_DIR, PROJECT_DIR, REPORT_DIR, portfolio_log_returns, stocks
from historical_risk import load_daily_returns
from monte_carlo import (COLORS, INK, INK_SOFT, load_portfolios, monte_carlo_cvar, monte_carlo_var,
                         portfolio_cumulative, simulate_bootstrap, simulate_normal)

RAW_DIR = PROJECT_DIR.parent  # risk-analysis_project: ไฟล์ Investing.com (US10Y, VIX, SPY)
SCENARIOS = {  # ชื่อ: (วันเริ่ม, วันจบ, คำอธิบาย)
    "2022_rate_hikes": ("2022-01-03", "2022-10-12", "Fed raised rates fast; 10Y yield ~1.6% -> ~4%; SPY bottom 12 Oct 2022"),
    "2025_04_tariff_shock": ("2025-04-03", "2025-04-08", "US tariffs announced after the close of 2 Apr 2025; sharp sell-off"),
}


# ---------------------------------------------------------------- input helpers

def load_investing_close(pattern: str, folder: Path = RAW_DIR) -> pd.Series | None:
    """Close series from one Investing.com CSV whose name contains `pattern` (None if missing)."""
    hits = [f for f in Path(folder).glob("*.csv") if pattern in f.name]
    if len(hits) != 1:
        return None
    raw = pd.read_csv(hits[0], encoding="utf-8-sig")
    dates = pd.to_datetime(raw.iloc[:, 0], format="%m/%d/%Y")
    close = pd.to_numeric(raw.iloc[:, 1].astype(str).str.replace(",", ""), errors="coerce")
    return pd.Series(close.to_numpy(), index=dates).sort_index().dropna()


def on_trading_days(series: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    """Value known at each trading day (last value on or before it, at most 5 days old)."""
    return series.reindex(series.index.union(days)).ffill(limit=5).loc[days]


def portfolio_path(window: pd.DataFrame, p: dict) -> pd.Series:
    """Cumulative portfolio log return over a window, starting from the portfolio's weights."""
    sim = window[stocks].to_numpy(dtype=float)[None, :, :]  # 1 path = ข้อมูลจริง
    cum = portfolio_cumulative(sim, p["weights"], p["rebalance"])[0]
    return pd.Series(cum, index=window.index)


def drawdown(cum: pd.Series) -> float:
    """Deepest fall from a running peak inside the window, in simple-return units."""
    value = np.exp(np.concatenate([[0.0], cum.to_numpy()]))
    return float((value / np.maximum.accumulate(value) - 1).min())


# ---------------------------------------------------------------- A. historical scenarios

def historical_scenarios(returns, portfolios, amount, spy=None, horizon=21):
    rows, paths = [], {}
    windows = {name: (pd.Timestamp(a), pd.Timestamp(b), note) for name, (a, b, note) in SCENARIOS.items()}
    for p in portfolios:
        # ช่วง 21 วันทำการที่แย่ที่สุดของพอร์ตนี้ (หาเองจากข้อมูล)
        series = portfolio_log_returns(returns[stocks], p["weights"])
        roll = series.rolling(horizon).sum()
        end = roll.idxmin()
        start = series.index[series.index.get_loc(end) - horizon + 1]
        own = {f"worst_{horizon}_days": (start, end, "worst rolling window of this portfolio")}
        for name, (a, b, note) in {**windows, **own}.items():
            window = returns.loc[a:b, stocks].dropna()
            if window.empty:
                continue
            cum = portfolio_path(window, p)
            total = float(cum.iloc[-1])
            row = {"Scenario": name, "Portfolio": p["name"], "Group": p["group"],
                   "Start": f"{window.index[0]:%Y-%m-%d}", "End": f"{window.index[-1]:%Y-%m-%d}",
                   "Days": len(window), "Return_Pct": np.expm1(total) * 100,
                   "Max_Drawdown_Pct": drawdown(cum) * 100,
                   "PnL_Amount": np.expm1(total) * amount, "Note": note}
            if spy is not None:
                s = spy.loc[window.index[0]:window.index[-1]]
                row["SPY_Return_Pct"] = np.expm1(s.sum()) * 100 if len(s) else np.nan
            rows.append(row)
            if name in SCENARIOS:  # เริ่มกราฟที่ 0 ณ วันทำการก่อนหน้าช่วงวิกฤต
                prev = returns.index[returns.index.get_loc(window.index[0]) - 1]
                paths[(name, p["name"])] = pd.concat([pd.Series([0.0], index=[prev]), cum])
    return pd.DataFrame(rows), paths


# ---------------------------------------------------------------- B. stressed Monte Carlo

def stressed_normal(values: np.ndarray, n_sims: int, horizon: int, seed: int,
                    vol_mult: float, corr: float) -> np.ndarray:
    """Multivariate normal with every stock's std x vol_mult and every pairwise correlation = corr."""
    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=1) * vol_mult
    k = values.shape[1]
    c = np.full((k, k), corr)
    np.fill_diagonal(c, 1.0)
    cov = np.outer(std, std) * c
    chol = np.linalg.cholesky(cov)
    z = np.random.default_rng(seed).standard_normal((n_sims, horizon, k))
    return z @ chol.T + mean


def stressed_monte_carlo(returns, portfolios, n_sims, seed, horizon, confidence, amount, vix=None,
                         vix_level=25.0, vol_mult=1.5, corr=0.8):
    values = returns[stocks].dropna()
    inputs = {
        "baseline_normal": ("normal, all days", simulate_normal(values.to_numpy(), n_sims, horizon, seed)),
        "baseline_bootstrap": ("bootstrap, all days", simulate_bootstrap(values.to_numpy(), n_sims, horizon, seed)),
        "bootstrap_2022": ("bootstrap from 2022 days only (rate-hike year)",
                           simulate_bootstrap(values.loc["2022"].to_numpy(), n_sims, horizon, seed)),
        f"normal_vol{vol_mult:g}_corr{corr:g}": (
            f"normal, every std x{vol_mult:g}, every correlation = {corr:g}",
            stressed_normal(values.to_numpy(), n_sims, horizon, seed, vol_mult, corr)),
    }
    if vix is not None:
        high = on_trading_days(vix, values.index) >= vix_level
        if high.sum() >= 20:
            inputs[f"bootstrap_vix{vix_level:g}"] = (
                f"bootstrap from days with VIX >= {vix_level:g} ({int(high.sum())} days)",
                simulate_bootstrap(values[high.to_numpy()].to_numpy(), n_sims, horizon, seed))
    rows = []
    for name, (note, sim) in inputs.items():
        for p in portfolios:
            total = portfolio_cumulative(sim, p["weights"], p["rebalance"])[:, -1]
            var = monte_carlo_var(total, confidence)[1]
            cvar = monte_carlo_cvar(total, confidence)
            rows.append({"Stress_Input": name, "Portfolio": p["name"], "Group": p["group"],
                         "Horizon_Days": horizon, "Confidence_Pct": confidence * 100,
                         "VaR_Log_Pct": var * 100, "CVaR_Log_Pct": cvar * 100,
                         "VaR_Loss_Amount": -np.expm1(-var) * amount,
                         "CVaR_Loss_Amount": -np.expm1(-cvar) * amount, "Note": note})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- C. interest-rate shock

def rate_betas(returns: pd.DataFrame, yield10: pd.Series) -> pd.DataFrame:
    """OLS beta of each stock's daily log return on the daily change of the 10Y yield (percentage points)."""
    days = returns[stocks].dropna().index
    dy = on_trading_days(yield10, days).diff()
    rows = []
    for s in stocks:
        frame = pd.concat([returns.loc[days, s], dy], axis=1, keys=["r", "dy"]).dropna()
        x, y = frame["dy"].to_numpy(), frame["r"].to_numpy()
        beta = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
        resid = y - (y.mean() + beta * (x - x.mean()))
        se = np.sqrt(resid.var(ddof=2) / ((len(x) - 1) * np.var(x, ddof=1)))
        rows.append({"Stock": s, "Beta_per_1pp": beta, "Std_Error": se, "t_stat": beta / se,
                     "Corr_with_dYield": np.corrcoef(x, y)[0, 1], "Days": len(x)})
    return pd.DataFrame(rows)


def rate_shock(portfolios, betas: pd.DataFrame, shocks, amount) -> pd.DataFrame:
    """Instant shock: stock log return = beta x shock; portfolio = ln(sum w (e^r - 1) + 1)."""
    b = betas.set_index("Stock").loc[stocks, "Beta_per_1pp"].to_numpy()
    rows = []
    for shock in shocks:
        stock_r = b * shock
        for p in portfolios:
            port = float(np.log1p(np.expm1(stock_r) @ p["weights"]))
            rows.append({"Shock_pp": shock, "Portfolio": p["name"], "Group": p["group"],
                         "Return_Pct": np.expm1(port) * 100, "PnL_Amount": np.expm1(port) * amount})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- plot

def save_plot(paths, scen_table, mc_table, main_names, amount, report_dir: Path) -> Path:
    import os
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".cache" / "matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = report_dir / "stress_test.png"
    palette = ["#257de0", "#f47230", "#2a9d8f", "#8e5bd8", "#7a7a7a"]
    fig, axes = plt.subplots(1, len(SCENARIOS) + 1, figsize=(6 * (len(SCENARIOS) + 1), 4.6))
    for ax, scen in zip(axes, SCENARIOS):
        for color, name in zip(palette, main_names):
            cum = paths.get((scen, name))
            if cum is None:
                continue
            ax.plot(cum.index, amount * np.exp(cum), color=color, linewidth=1.6, label=name)
            eq = paths.get((scen, f"{name}_Equal4"))
            if eq is not None:
                ax.plot(eq.index, amount * np.exp(eq), color=color, linewidth=1, linestyle="--")
        spy = scen_table[(scen_table.Scenario == scen)]["SPY_Return_Pct"].dropna() if "SPY_Return_Pct" in scen_table else []
        title = scen.replace("_", " ")
        if len(spy):
            title += f"  (SPY {spy.iloc[0]:+.1f}%)"
        ax.set_title(title, fontsize=10)
        ax.axhline(amount, color=INK_SOFT, linewidth=0.8)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
        ax.tick_params(axis="x", labelrotation=30)
    axes[0].set_ylabel("portfolio value (solid = selected, dashed = Equal_4)")
    axes[0].legend(fontsize=8, frameon=False)
    ax = axes[-1]
    sub = mc_table[mc_table.Portfolio.isin(main_names)]
    inputs = list(dict.fromkeys(sub.Stress_Input))
    x = np.arange(len(inputs))
    width = 0.8 / len(main_names)
    for i, (color, name) in enumerate(zip(palette, main_names)):
        vals = sub[sub.Portfolio == name].set_index("Stress_Input").loc[inputs, "VaR_Log_Pct"]
        ax.bar(x + i * width - 0.4 + width / 2, vals, width, color=color, label=name)
    ax.set_xticks(x, [s.replace("_", "\n") for s in inputs], fontsize=7)
    conf = sub.Confidence_Pct.iloc[0]
    hor = sub.Horizon_Days.iloc[0]
    ax.set_title(f"{hor}-day VaR {conf:g}% under stressed inputs", fontsize=10)
    ax.set_ylabel("VaR (log %)")
    fig.suptitle("Stress test: real crisis windows and stressed Monte Carlo", color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--returns", type=Path, default=DATA_DIR / "daily_returns.csv")
    parser.add_argument("--grid-top", type=Path, default=DATA_DIR / "grid_search_top.csv")
    parser.add_argument("--locked", type=Path, default=DATA_DIR / "sharpe_locked_portfolio.csv")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR, help="folder with Investing.com US10Y/VIX/SPY CSVs")
    parser.add_argument("--sims", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--horizon", type=int, default=21)
    parser.add_argument("--confidence", type=float, default=0.99)
    parser.add_argument("--amount", type=float, default=100000)
    parser.add_argument("--shocks", nargs="+", type=float, default=[1.0, 2.0], help="10Y yield jumps in pp")
    args = parser.parse_args()

    returns = load_daily_returns(args.returns)
    portfolios = load_portfolios(args.grid_top, args.locked)
    main_names = [p["name"] for p in portfolios if "Equal" not in p["name"]]
    yield10 = load_investing_close("10 ปี", args.raw_dir)
    vix = load_investing_close("Volatility", args.raw_dir)
    spy_close = load_investing_close("SPY", args.raw_dir)
    spy = np.log(spy_close).diff().dropna() if spy_close is not None else None

    scen, paths = historical_scenarios(returns, portfolios, args.amount, spy, args.horizon)
    mc = stressed_monte_carlo(returns, portfolios, args.sims, args.seed, args.horizon,
                              args.confidence, args.amount, vix)
    outputs = {"stress_scenarios.csv": scen, "stress_monte_carlo.csv": mc}
    betas = shock = None
    if yield10 is not None:
        betas = rate_betas(returns, yield10)
        shock = rate_shock(portfolios, betas, args.shocks, args.amount)
        outputs.update({"stress_rate_betas.csv": betas, "stress_rate_shock.csv": shock})
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in outputs.items():
        table.to_csv(DATA_DIR / name, index=False, encoding="utf-8-sig", float_format="%.4f")
    png = save_plot(paths, scen, mc, main_names, args.amount, REPORT_DIR)
    meta = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "returns": str(args.returns.resolve()), "simulations": args.sims, "seed": args.seed,
        "horizon_days": args.horizon, "confidence": args.confidence, "amount": args.amount,
        "scenarios": SCENARIOS, "rate_shocks_pp": args.shocks,
        "inputs_found": {"US10Y": yield10 is not None, "VIX": vix is not None, "SPY": spy is not None},
        "assumptions": [
            "historical windows replay real daily returns on the portfolio's starting weights",
            "selected portfolios keep their holding rule (buy and hold or daily rebalance); Equal_4 = same stocks 25% each",
            "SPY from Investing.com close (no dividends) - context only",
            "rate beta: OLS of daily stock log return on daily change of 10Y yield (pp); shock applied instantly and linearly",
            "stressed normal: std x1.5 and all correlations 0.8 (diversification fails in a crisis)",
        ],
        "outputs": [f"data/{n}" for n in outputs] + ["reports/stress_test.png"],
    }
    (REPORT_DIR / "stress_test_run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    pd.set_option("display.width", 200)
    fmt = lambda v: f"{v:,.2f}"
    print("A. Historical scenarios (return / max drawdown, %):")
    print(scen.drop(columns=["Group", "Note"]).to_string(index=False, float_format=fmt))
    print(f"\nB. Stressed Monte Carlo ({args.horizon}-day VaR/CVaR {args.confidence:.0%}):")
    print(mc.pivot(index="Portfolio", columns="Stress_Input", values="VaR_Log_Pct").to_string(float_format=fmt))
    if betas is not None:
        print("\nC. Rate beta (log return per +1pp in 10Y yield):")
        print(betas.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(shock.pivot(index="Portfolio", columns="Shock_pp", values="Return_Pct").to_string(float_format=fmt))
    else:
        print("\nC. skipped: US 10Y yield file not found in", args.raw_dir)
    for n in outputs:
        print("Saved:", DATA_DIR / n)
    print("Saved:", png)
    print("Saved:", REPORT_DIR / "stress_test_run.json")


if __name__ == "__main__":
    main()
