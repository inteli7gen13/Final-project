"""Run the grid search for every dashboard setting and export dashboard_data.json."""

# สร้าง dashboard_data.json ที่มีผลครบทุกตัวเลือกที่ผู้ใช้เลือกได้ในแดชบอร์ด:
#   ระดับ VaR (95/99) x เป้าหมายพอร์ต (4 แบบ) x น้ำหนักสูงสุดต่อหุ้น
# เงินลงทุนไม่ต้องคำนวณใหม่ แดชบอร์ดเอา % ไปคูณเงินเองได้

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from data_loader import DATA_DIR, REPORT_DIR, WINDOW_YEARS, stocks, groups, growth_from_log, portfolio_log_returns
from historical_risk import load_daily_returns, historical_var
from parametric_var import parametric_var
from var_methods import METHODS, var_by_method
from grid_search import remainder_weight_grid

GOALS = {  # id: (คอลัมน์ที่ใช้จัดอันดับ, เรียงน้อยไปมาก?, ป้ายภาษาไทย)
    "sharpe": ("Sharpe", False, "Sharpe สูงสุด"),
    "min_vol": ("Vol", True, "ความเสี่ยงต่ำสุด"),
    "min_var": ("VaR", True, "VaR ต่ำสุด"),
    "max_return": ("Return", False, "ผลตอบแทนสูงสุด"),
}
DATE_FMT = "%Y-%m-%d"


def clean(obj):
    """Make values JSON-safe and compact (numpy -> python, NaN/inf -> null, round floats)."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return round(float(obj), 6) if math.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def port_series(df: pd.DataFrame, w: np.ndarray) -> pd.Series:
    """Daily portfolio log return: simple-weighted then converted back to log."""
    return portfolio_log_returns(df[stocks], w)


def metrics(port: pd.Series, rf: float, conf: float, method: str = "historical") -> dict:
    """Annualized stats + VaR (chosen method, plus both pure methods) + CVaR of a daily log-return series.

    VaR and CVaR are in log-return units; money lost = 1 - exp(-VaR).
    """
    ann_ret = port.mean() * 252
    vol = port.std(ddof=1) * np.sqrt(252)
    zero_vol = (port.max() - port.min()) <= 1e-14 if len(port) else True
    hist = historical_var(port, conf)[1]
    param = parametric_var(port, conf)[1]
    var = var_by_method(port, conf, method)[1]
    tail = port[port <= -var]  # CVaR = ค่าเฉลี่ยของวันที่ขาดทุนเกิน VaR ของวิธีที่เลือก
    return {
        "annual_return": ann_ret,
        "annual_vol": vol,
        "sharpe": (ann_ret - rf) / vol if (not zero_vol and vol > 0) else None,
        "var": var,
        "historical_var": hist,
        "parametric_var": param,
        "cvar": -tail.mean() if len(tail) else var,
    }


def drawdown(port: pd.Series):
    """Drawdown series (with a baseline day), max drawdown (negative), trading days to recover."""
    value = growth_from_log(port)
    value = pd.concat([pd.Series([1.0], index=[value.index[0] - pd.offsets.BDay(1)]), value])
    peak = value.cummax()
    dd = value / peak - 1
    trough = dd.idxmin()
    after = value.loc[trough:]
    back = after[after >= peak.loc[trough]]
    recovery = int(len(after.loc[:back.index[0]]) - 1) if len(back) else None
    return dd, float(dd.min()), recovery


def search(train: pd.DataFrame, W: np.ndarray, rf: float, conf: float, method: str) -> pd.DataFrame:
    """Evaluate every group x weight set on the train window (vectorized)."""
    frames = []
    for group in groups:
        P = portfolio_log_returns(train[list(group)].to_numpy(), W)  # วัน x ชุดน้ำหนัก (log)
        mean, vol = P.mean(axis=0) * 252, P.std(axis=0, ddof=1) * np.sqrt(252)
        hist = -np.quantile(P, 1 - conf, axis=0, method="linear")
        param = -(P.mean(axis=0) + NormalDist().inv_cdf(1 - conf) * P.std(axis=0, ddof=1))
        if method == "monte_carlo":  # ไม่มีสูตรแบบเวกเตอร์ จึงจำลองทีละชุดน้ำหนัก
            var = np.array([var_by_method(pd.Series(P[:, j]), conf, method)[1] for j in range(P.shape[1])])
        else:
            var = {"historical": hist, "parametric": param,
                   "average": (hist + param) / 2, "max": np.maximum(hist, param)}[method]
        mask = P <= -var
        count = mask.sum(axis=0)
        cvar = np.where(count > 0, -(np.where(mask, P, 0).sum(axis=0) / np.maximum(count, 1)), var)
        full = np.zeros((len(W), len(stocks)))
        for i, s in enumerate(group):
            full[:, stocks.index(s)] = W[:, i]
        frame = pd.DataFrame(full, columns=stocks)
        frame["Group"] = "+".join(group)
        frame["Return"], frame["Vol"] = mean, vol
        zero_vol = np.ptp(P, axis=0) <= 1e-14
        frame["Sharpe"] = np.divide(
            mean - rf, vol, out=np.full_like(mean, np.nan, dtype=float), where=~zero_vol & (vol > 0)
        )
        frame["VaR"], frame["CVaR"] = var, cvar
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def build_scenario(top: pd.DataFrame, ctx: dict, conf: float):
    """Everything the dashboard shows for one (confidence, goal, max weight) setting."""
    train, test, rf = ctx["train"], ctx["test"], ctx["rf"]
    keep = ("annual_return", "annual_vol", "sharpe", "var", "cvar")
    ranking = []
    for i, row in top.iterrows():
        w = row[stocks].to_numpy(dtype=float)
        tr = metrics(port_series(train, w), rf, conf, ctx["method"])
        te = metrics(port_series(test, w), rf, conf, ctx["method"])
        ranking.append({
            "rank": i + 1, "group": row["Group"],
            "weights": {s: float(x) for s, x in zip(stocks, w) if x > 0},
            "train": {k: tr[k] for k in keep}, "test": {k: te[k] for k in keep},
        })

    best_w = top.iloc[0][stocks].to_numpy(dtype=float)

    # ภาพรวมพอร์ต: น้ำหนักที่เลือก ใช้ข้อมูลทั้งช่วง (in-sample) ค่าเริ่มต้น 1.0 = เงินลงทุนตั้งต้น
    full = port_series(ctx["returns"], best_w)
    ov = metrics(full, rf, conf, ctx["method"])
    value_index = [1.0] + growth_from_log(full).tolist()
    total_return = float(np.expm1(full.sum()))

    # เทียบกับ benchmark: ถือเท่ากันทุกหุ้น (เหมือน equalWeight ใน portfolioEngine.ts)
    equal_w = ctx["equal_w"]
    bench = port_series(ctx["returns"], equal_w)
    bm = metrics(bench, rf, conf, ctx["method"])
    bench_total = float(np.expm1(bench.sum()))
    overview = {
        "weights": {s: float(x) for s, x in zip(stocks, best_w) if x > 0},
        "total_return": total_return,
        "max_drawdown": drawdown(full)[1],
        **ov,
        "benchmark_total_return": bench_total,
        "benchmark_annual_return": bm["annual_return"],
        "benchmark_annual_vol": bm["annual_vol"],
        "benchmark_sharpe": bm["sharpe"],
        "profit_per_unit": total_return,  # กำไรเป็นสัดส่วนของเงินลงทุน (คูณเงินลงทุนได้กำไรเป็นบาท)
        "outperformance": total_return - bench_total,
        "vol_diff_vs_benchmark": ov["annual_vol"] - bm["annual_vol"],
        "value_index": value_index,
    }

    # ตารางผลการคัดเลือกหุ้นรายตัว จัดอันดับตาม Sharpe รายหุ้น (ข้อมูลทั้งช่วง)
    rows = []
    for j, stock in enumerate(stocks):
        r = ctx["returns"][stock]
        ann_ret, ann_vol = r.mean() * 252, r.std(ddof=1) * np.sqrt(252)
        rows.append({
            "stock": stock, "annual_return": ann_ret, "annual_vol": ann_vol,
            "sharpe": (ann_ret - rf) / ann_vol if ann_vol > 0 else None,
            "weight": float(best_w[j]), "selected": bool(best_w[j] > 0),
        })
    rows.sort(key=lambda x: -(x["sharpe"] if x["sharpe"] is not None else float("-inf")))
    stock_table = [{"rank": i + 1, **row} for i, row in enumerate(rows)]
    counts, edges = np.histogram(full * 100, bins=20)
    var_chart = {"edges_pct": edges.tolist(), "counts": counts.tolist(),
                 "historical_var": ov["historical_var"], "parametric_var": ov["parametric_var"],
                 "chosen_var": ov["var"], "method": ctx["method"]}

    # backtest out-of-sample: น้ำหนักและ VaR จาก train ทดสอบกับ test
    p_train, p_test = port_series(train, best_w), port_series(test, best_w)
    var_train = var_by_method(p_train, conf, ctx["method"])[1]
    n, prob = len(p_test), 1 - conf
    breaches = int((p_test < -var_train).sum())
    expected = n * prob
    limit = math.ceil(expected + 2 * math.sqrt(n * prob * (1 - prob)))
    dd, max_dd, recovery = drawdown(p_test)
    t = metrics(p_test, rf, conf, ctx["method"])
    vs_bench = float(np.exp(p_test.sum()) - np.exp(port_series(test, ctx["equal_w"]).sum()))
    criteria = [
        {"name": "Sharpe Ratio", "rule": f"> {ctx['min_sharpe']:.2f}", "value": t["sharpe"],
         "passed": bool(t["sharpe"] is not None and t["sharpe"] > ctx["min_sharpe"])},
        {"name": "Max Drawdown", "rule": f"< {ctx['max_dd']:.1%}", "value": max_dd,
         "passed": bool(-max_dd < ctx["max_dd"])},
        {"name": "วันที่ขาดทุนเกิน VaR", "rule": f"<= {limit} วัน", "value": breaches,
         "passed": bool(breaches <= limit)},
        {"name": "เทียบกับ Benchmark (ถือเท่ากัน 6 หุ้น)", "rule": "ชนะ", "value": vs_bench,
         "passed": bool(vs_bench > 0)},
    ]
    backtest = {
        "var_used": var_train, "var_breaches": breaches, "expected_breaches": expected,
        "max_drawdown": max_dd, "recovery_days": recovery, "sharpe": t["sharpe"],
        "vs_benchmark": vs_bench, "drawdown": dd.tolist(),
        "criteria": criteria, "all_passed": all(c["passed"] for c in criteria),
    }
    scenario = {"overview": overview, "ranking": ranking, "stock_table": stock_table,
                "var_chart": var_chart, "backtest": backtest}
    return scenario, [d.strftime(DATE_FMT) for d in dd.index]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--returns", type=Path, default=DATA_DIR / "daily_returns.csv")
    p.add_argument("--out", type=Path, default=REPORT_DIR / "dashboard_data.json")
    p.add_argument("--amount", type=float, default=1_000_000, help="default investment amount shown")
    p.add_argument("--confidences", nargs="+", type=float, default=[0.95, 0.99])
    p.add_argument("--goals", nargs="+", choices=list(GOALS), default=list(GOALS))
    p.add_argument("--var-method", choices=METHODS, default="historical",
                   help="historical / parametric / average / max")
    p.add_argument("--max-weights", nargs="+", type=float, default=[0.30, 0.40, 0.50])
    p.add_argument("--min-weight", type=float, default=0.10)
    p.add_argument("--step", type=float, default=0.10)
    p.add_argument("--train-ratio", type=float, default=0.7)
    p.add_argument("--rf", type=float, default=0.02)
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--min-sharpe", type=float, default=0.80, help="backtest pass criterion")
    p.add_argument("--max-dd", type=float, default=0.15, help="backtest pass criterion")
    a = p.parse_args()

    try:
        raw = load_daily_returns(a.returns)
    except (ValueError, OSError) as error:
        p.exit(1, f"Cannot load returns: {error}\n")

    stock_var = [{"stock": s, "var95": historical_var(raw[s].dropna(), 0.95)[1],
                  "var99": historical_var(raw[s].dropna(), 0.99)[1]} for s in stocks]
    returns = raw.dropna()
    split = int(len(returns) * a.train_ratio)
    train, test = returns.iloc[:split], returns.iloc[split:]
    equal_w = np.full(len(stocks), 1 / len(stocks))
    ctx = {"train": train, "test": test, "returns": returns, "rf": a.rf, "equal_w": equal_w,
           "min_sharpe": a.min_sharpe, "max_dd": a.max_dd, "method": a.var_method}

    scenarios, backtest_dates = {}, None
    for max_w in a.max_weights:
        try:
            W = remainder_weight_grid(len(groups[0]), a.step, a.min_weight, max_w)
        except ValueError as error:
            p.error(str(error))
        if len(W) == 0:
            print(f"Skip max weight {max_w:.0%}: no weight set fits the limits")
            continue
        for conf in a.confidences:
            results = search(train, W, a.rf, conf, a.var_method)
            for goal in a.goals:
                col, ascending, _ = GOALS[goal]
                top = (
                    results.sort_values(col, ascending=ascending, kind="stable", na_position="last")
                    .head(a.top)
                    .reset_index(drop=True)
                )
                key = f"{round(conf * 100)}_{goal}_{round(max_w * 100)}"
                scenarios[key], backtest_dates = build_scenario(top, ctx, conf)
    if not scenarios:
        p.exit(1, "No scenario could be built. Check --max-weights and --min-weight.\n")

    full_equal = port_series(returns, equal_w)
    equal_index = [1.0] + growth_from_log(full_equal).tolist()
    base = returns.index[0] - pd.offsets.BDay(1)
    first_key = next(iter(scenarios))
    default_key = "95_sharpe_40" if "95_sharpe_40" in scenarios else first_key
    data = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "default_amount": a.amount,
            "default_scenario": default_key,
            "var_method": a.var_method,
            "scenario_key": "{confidence_pct}_{goal}_{max_weight_pct}",
            "options": {
                "confidence": a.confidences,
                "goals": [{"id": g, "label": GOALS[g][2]} for g in a.goals],
                "max_weight": a.max_weights,
            },
            "lookback": f"{WINDOW_YEARS} ปี (ตามข้อมูลใน daily_returns.csv)",
            "risk_free": a.rf, "min_weight": a.min_weight, "step": a.step,
            "return_type": "log",
            "notes": ["overview ใช้ข้อมูลทั้งช่วง (in-sample) ส่วน backtest เป็น out-of-sample",
                      "return รายวัน, VaR, CVaR และฮิสโตแกรมอยู่ในหน่วย log return",
                      "เงินที่เสียตาม VaR = (1 - e^(-VaR)) x เงินลงทุน ให้แดชบอร์ดคำนวณเอง",
                      "total_return และ value_index เป็นผลตอบแทนปกติ (expm1 ของผลรวม log return)"],
        },
        "data_period": {
            "start": returns.index[0].strftime(DATE_FMT), "end": returns.index[-1].strftime(DATE_FMT),
            "trading_days": len(returns), "train_days": len(train), "test_days": len(test),
            "test_start": test.index[0].strftime(DATE_FMT), "dropped_rows": len(raw) - len(returns),
        },
        "dates": [base.strftime(DATE_FMT)] + [d.strftime(DATE_FMT) for d in returns.index],
        "equal_weight": {"value_index": equal_index, "total_return": float(np.expm1(full_equal.sum()))},
        "backtest_dates": backtest_dates,
        "correlation": {"stocks": stocks, "matrix": returns.corr().to_numpy().tolist()},
        "stock_var": stock_var,
        "scenarios": scenarios,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(clean(data), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    size_kb = a.out.stat().st_size / 1024
    print(f"Saved: {a.out.resolve()} ({size_kb:.0f} KB, {len(scenarios)} scenarios)")
    d = scenarios[default_key]
    print(f"VaR method: {a.var_method}")
    print(f"Default scenario {default_key}: "
          + ", ".join(f"{s} {w:.0%}" for s, w in d["overview"]["weights"].items()))
    sharpe_text = f"{d['overview']['sharpe']:.2f}" if d["overview"]["sharpe"] is not None else "N/A"
    print(f"  Sharpe {sharpe_text} | VaR {d['overview']['var']:.2%} | "
          f"backtest passed all: {d['backtest']['all_passed']}")


if __name__ == "__main__":
    main()
