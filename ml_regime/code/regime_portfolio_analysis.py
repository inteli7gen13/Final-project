"""ขั้นที่ 2: พฤติกรรมหุ้นและ VaR ของพอร์ตแยกตาม regime

รัน:  python code/regime_portfolio_analysis.py   (หลังรัน regime_detection.py)

ใช้ regime จาก HMM แบบ filtered (data/regimes.csv)
- ส่วนที่ 1 (บรรยายลักษณะ): หุ้นแต่ละตัวในวันที่อยู่ regime ใด ใช้ป้ายของวันนั้นเอง
- ส่วนที่ 2–3 (พยากรณ์ VaR): วัน t ใช้ regime ที่รู้ ณ สิ้นวัน t−1 เท่านั้น
  เพราะป้ายของวัน t คำนวณจากผลตอบแทนวัน t เอง ถ้าใช้จะเป็น look-ahead
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2

from common import (config, ensure_dirs, historical_var, load_daily_returns,
                    portfolio_log_returns, portfolio_weights)


def kupiec(n: int, x: int, p: float):
    """Kupiec POF test: จำนวน breach x จาก n วัน สอดคล้องกับอัตราคาด p หรือไม่ (คืน LR, p-value)"""
    if n == 0:
        return np.nan, np.nan

    def loglik(rate):
        a = (n - x) * np.log(1 - rate) if x < n else 0.0
        b = x * np.log(rate) if x > 0 else 0.0
        return a + b

    lr = -2 * (loglik(p) - loglik(x / n))
    return float(lr), float(chi2.sf(lr, df=1))


def warn_text(n: int, expected: float) -> str:
    if n < config.MIN_DAYS_WARNING or expected < 5:
        return f"ระวัง: มีเพียง {n} วัน (คาด breach {expected:.1f} ครั้ง) ผลทางสถิติไม่แน่นอนสูง"
    return ""


# ---------------------------------------------------------------- ส่วนที่ 1

def stock_behaviour(returns: pd.DataFrame, regimes: pd.DataFrame, names: list):
    data = returns.join(regimes[["hmm_regime"]], how="inner")
    assets = config.STOCKS + ["SPY"]
    rows, corr_rows = [], []
    for name in names:
        sub = data[data["hmm_regime"] == name]
        n = len(sub)
        spy_var = sub["SPY"].var()
        for asset in assets:
            r = sub[asset]
            rows.append({
                "regime": name, "regime_en": config.REGIME_LABELS_EN[name], "asset": asset, "days": n,
                "vol_annual_pct": r.std() * np.sqrt(config.TRADING_DAYS) * 100,
                "mean_return_annual_pct": r.mean() * config.TRADING_DAYS * 100,
                "beta_vs_spy": r.cov(sub["SPY"]) / spy_var if asset != "SPY" else 1.0,
                "corr_with_spy": r.corr(sub["SPY"]) if asset != "SPY" else 1.0,
                "worst_day_pct": r.min() * 100,
            })
        corr = sub[config.STOCKS].corr().to_numpy()
        pairs = corr[np.triu_indices(len(config.STOCKS), k=1)]
        corr_rows.append({"regime": name, "regime_en": config.REGIME_LABELS_EN[name], "days": n,
                          "avg_pairwise_corr_6_stocks": pairs.mean(),
                          "min_pair_corr": pairs.min(), "max_pair_corr": pairs.max()})
    return pd.DataFrame(rows), pd.DataFrame(corr_rows)


# ---------------------------------------------------------------- ส่วนที่ 2–3

def var_backtest(port: pd.Series, regimes: pd.DataFrame, names: list):
    """VaR จาก train -> นับ breach บน test แยกตาม regime + VaR แบบมีเงื่อนไขตาม regime"""
    frame = pd.DataFrame({"ret": port}).join(regimes[["split", "hmm_regime"]], how="inner")
    frame["regime_prev"] = frame["hmm_regime"].shift(1)       # regime ที่รู้ ณ สิ้นวันก่อนหน้า
    frame = frame.dropna(subset=["regime_prev"])
    train, test = frame[frame["split"] == "train"], frame[frame["split"] == "test"].copy()

    summary, conditional, daily = [], [], {}
    for conf in config.CONFIDENCES:
        p = 1 - conf
        label = f"{round(conf * 100)}"
        var_all = historical_var(train["ret"], conf)
        # VaR แบบมีเงื่อนไข: ใช้วัน train ที่ regime (ของวันก่อนหน้า) เท่ากัน
        var_by_regime, train_days = {}, {}
        for name in names:
            sample = train.loc[train["regime_prev"] == name, "ret"]
            train_days[name] = len(sample)
            # ถ้าวัน train ใน regime นั้นน้อยเกินไป ใช้ VaR ปกติแทน (ระบุในตาราง)
            var_by_regime[name] = historical_var(sample, conf) if len(sample) >= 30 else var_all
        test[f"var_{label}"] = var_all
        test[f"cvar_{label}"] = test["regime_prev"].map(var_by_regime)
        test[f"breach_{label}"] = test["ret"] < -var_all
        test[f"cbreach_{label}"] = test["ret"] < -test[f"cvar_{label}"]

        groups = [("ทั้งหมด", test)] + [(n, test[test["regime_prev"] == n]) for n in names]
        for group, part in groups:
            n = len(part)
            expected = n * p
            for method, col, var_col in (("VaR ปกติ (train ทั้งหมด)", f"breach_{label}", f"var_{label}"),
                                         ("VaR ตาม regime", f"cbreach_{label}", f"cvar_{label}")):
                x = int(part[col].sum()) if n else 0
                lr, pv = kupiec(n, x, p)
                row = {"confidence_pct": conf * 100, "regime_prev_day": group, "method": method,
                       "test_days": n, "breaches": x, "expected": expected,
                       "breach_rate_pct": 100 * x / n if n else np.nan, "expected_rate_pct": 100 * p,
                       "avg_var_pct": part[var_col].mean() * 100 if n else np.nan,
                       "kupiec_LR": lr, "kupiec_p_value": pv,
                       "kupiec_verdict": ("" if n == 0 else
                                          "ปฏิเสธ (จำนวน breach ไม่สอดคล้อง)" if pv < 0.05 else "ไม่ปฏิเสธ"),
                       "warning": warn_text(n, expected)}
                (summary if method.startswith("VaR ปกติ") else conditional).append(row)
        for name in names:
            conditional.append({"confidence_pct": conf * 100, "regime_prev_day": name,
                                "method": "VaR ตาม regime: ค่า VaR ที่ใช้",
                                "test_days": int((test["regime_prev"] == name).sum()),
                                "avg_var_pct": var_by_regime[name] * 100,
                                "warning": f"VaR คำนวณจากวัน train {train_days[name]} วัน"
                                           + (" (น้อยกว่า 30 วัน ใช้ VaR ปกติแทน)" if train_days[name] < 30 else "")})
    return pd.DataFrame(summary), pd.DataFrame(conditional), test


# ---------------------------------------------------------------- กราฟ

def plot_beta(stock_table, names, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    stocks = config.STOCKS
    width = 0.8 / len(names)
    x = np.arange(len(stocks))
    for ax, metric, title in ((axes[0], "beta_vs_spy", "Beta vs SPY by regime"),
                              (axes[1], "vol_annual_pct", "Annualized volatility (%) by regime")):
        for i, name in enumerate(names):
            sub = stock_table[(stock_table["regime"] == name)].set_index("asset").loc[stocks]
            days = int(sub["days"].iloc[0])
            ax.bar(x + (i - (len(names) - 1) / 2) * width, sub[metric], width * 0.92,
                   color=config.REGIME_COLORS[name], label=f"{config.REGIME_LABELS_EN[name]} ({days} days)")
        if metric == "beta_vs_spy":
            ax.axhline(1, color="#666666", linewidth=0.8, linestyle="--")
        ax.set_xticks(x, stocks)
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].legend(fontsize=8.5, frameon=False, ncol=2)
    fig.suptitle("Stock behaviour by HMM regime (filtered labels, all dates)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_var(tests: dict, names: list, path, conf=0.95):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    label = f"{round(conf * 100)}"
    fig, axes = plt.subplots(len(tests), 1, figsize=(14, 3.8 * len(tests)), sharex=True, squeeze=False)
    for ax, (name, test) in zip(axes[:, 0], tests.items()):
        regimes = test["regime_prev"].to_numpy()
        dates = list(test.index) + [test.index[-1] + pd.Timedelta(days=1)]
        start = 0
        for i in range(1, len(regimes) + 1):
            if i == len(regimes) or regimes[i] != regimes[start]:
                ax.axvspan(dates[start], dates[i], color=config.REGIME_COLORS[regimes[start]], alpha=0.18, linewidth=0)
                start = i
        ax.plot(test.index, test["ret"] * 100, color="#4a4a4a", linewidth=0.7)
        ax.plot(test.index, -test[f"var_{label}"] * 100, color="#257de0", linewidth=1.6, linestyle="--")
        ax.step(test.index, -test[f"cvar_{label}"] * 100, color="#191919", linewidth=1.4, where="post")
        b1 = test[test[f"breach_{label}"]]
        b2 = test[test[f"cbreach_{label}"]]
        ax.scatter(b1.index, b1["ret"] * 100, s=34, facecolors="none", edgecolors="#257de0", linewidths=1.3, zorder=4)
        ax.scatter(b2.index, b2["ret"] * 100, s=10, color="#191919", zorder=5)
        ax.set_title(f"{name}: breaches {int(b1.shape[0])} (normal VaR) vs {int(b2.shape[0])} (regime VaR), "
                     f"expected {len(test) * (1 - conf):.1f} over {len(test)} test days", loc="left", fontsize=11)
        ax.set_ylabel("Daily log return (%)")
        ax.grid(alpha=0.2)
    handles = [Line2D([], [], color="#4a4a4a", linewidth=0.8, label="Portfolio daily log return"),
               Line2D([], [], color="#257de0", linestyle="--", linewidth=1.6, label=f"-VaR {label}% (train, all days)"),
               Line2D([], [], color="#191919", linewidth=1.4, label=f"-VaR {label}% (train days in same regime)"),
               Line2D([], [], marker="o", markerfacecolor="none", markeredgecolor="#257de0", linestyle="none", label="breach: normal VaR"),
               Line2D([], [], marker="o", color="#191919", markersize=4, linestyle="none", label="breach: regime VaR")]
    handles += [Patch(color=config.REGIME_COLORS[n], alpha=0.35, label=f"{config.REGIME_LABELS_EN[n]} (previous day)") for n in names]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8.5, frameon=False)
    fig.suptitle(f"Test period VaR {label}% backtest: normal vs regime-conditional", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    ensure_dirs()
    regimes = pd.read_csv(config.DATA_OUT / "regimes.csv", parse_dates=["date"], index_col="date", encoding="utf-8-sig")
    market = pd.read_csv(config.DATA_OUT / "market_features.csv", parse_dates=["date"], index_col="date", encoding="utf-8-sig")
    n_states = sum(c.startswith("p_") for c in regimes.columns)
    names = config.REGIME_NAMES[n_states]

    returns = load_daily_returns().join(market[["spy_ret"]].rename(columns={"spy_ret": "SPY"}), how="inner").dropna()
    print(f"ใช้ {len(returns)} วัน | regime: {names}")

    # ---- ส่วนที่ 1
    stock_table, corr_table = stock_behaviour(returns, regimes, names)
    stock_table.to_csv(config.TABLE_DIR / "stock_by_regime.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    corr_table.to_csv(config.TABLE_DIR / "correlation_by_regime.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    stress = names[-1]
    s = stock_table[(stock_table["regime"] == stress) & (stock_table["asset"] != "SPY")].sort_values("beta_vs_spy")
    spy_ret = stock_table.query("regime == @stress and asset == 'SPY'")["mean_return_annual_pct"].iloc[0]
    print(f"\nช่วง{stress} ({int(s['days'].iloc[0])} วัน): SPY ผลตอบแทนเฉลี่ยต่อปี {spy_ret:.1f}%")
    print(s[["asset", "beta_vs_spy", "vol_annual_pct", "mean_return_annual_pct"]].round(2).to_string(index=False))
    print("\ncorrelation เฉลี่ยระหว่างหุ้น 6 ตัว:\n", corr_table[["regime", "days", "avg_pairwise_corr_6_stocks"]].round(3).to_string(index=False))

    # ---- ส่วนที่ 2–3
    summaries, conditionals, tests = [], [], {}
    for name, (weights, source) in portfolio_weights().items():
        port = portfolio_log_returns(returns[config.STOCKS], weights)
        summary, conditional, test = var_backtest(port, regimes, names)
        for table in (summary, conditional):
            table.insert(0, "portfolio", name)
            table.insert(1, "weights", ", ".join(f"{s} {100 * w:.0f}%" for s, w in weights.items() if w > 0))
        summaries.append(summary)
        conditionals.append(conditional)
        tests[name] = test
        print(f"\nพอร์ต {name} ({source})")
    summary = pd.concat(summaries, ignore_index=True)
    conditional = pd.concat(conditionals, ignore_index=True)
    summary.to_csv(config.TABLE_DIR / "var_breaches_by_regime.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    conditional.to_csv(config.TABLE_DIR / "var_regime_conditional.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    compare = pd.concat([summary, conditional[conditional["method"] == "VaR ตาม regime"]])
    compare = compare[compare["regime_prev_day"] == "ทั้งหมด"]
    print("\nเทียบ VaR ปกติกับ VaR ตาม regime (ทั้งช่วง test):")
    print(compare[["portfolio", "confidence_pct", "method", "test_days", "breaches", "expected",
                   "avg_var_pct", "kupiec_p_value"]].round(3).to_string(index=False))
    by_regime = summary[summary["regime_prev_day"] != "ทั้งหมด"]
    print("\nVaR ปกติ: breach แยกตาม regime (ของวันก่อนหน้า):")
    print(by_regime[["portfolio", "confidence_pct", "regime_prev_day", "test_days", "breaches", "expected",
                     "kupiec_p_value", "warning"]].round(3).to_string(index=False))

    plot_beta(stock_table, names, config.FIG_DIR / "stock_beta_vol_by_regime.png")
    plot_var(tests, names, config.FIG_DIR / "var_backtest_by_regime.png")
    print("\nบันทึก reports/tables/{stock_by_regime, correlation_by_regime, var_breaches_by_regime, var_regime_conditional}.csv")
    print("บันทึก reports/figures/{stock_beta_vol_by_regime, var_backtest_by_regime}.png")


if __name__ == "__main__":
    main()
