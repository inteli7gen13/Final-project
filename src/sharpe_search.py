"""Train/validation selection followed by one holdout buy-and-hold backtest."""

import argparse
import hashlib
from itertools import product
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import DATA_DIR, REPORT_DIR, PROJECT_DIR, groups, stocks
from historical_risk import load_daily_returns


def coarse_grid():
    candidates = set()
    for remainder in range(4):
        other = [i for i in range(4) if i != remainder]
        for triple in product(range(5, 36, 3), repeat=3):
            rest = 100 - sum(triple)
            if 5 <= rest <= 35:
                w = [0] * 4
                for i, value in zip(other, triple):
                    w[i] = value
                w[remainder] = rest
                candidates.add(tuple(w))
    return np.array(sorted(candidates), dtype=int)


def fine_grid(center):
    candidates = []
    for first in product(*(range(max(5, int(w)-2), min(35, int(w)+2)+1) for w in center[:3])):
        last = 100 - sum(first)
        if max(5, center[3]-2) <= last <= min(35, center[3]+2):
            candidates.append((*first, last))
    return np.array(candidates, dtype=int)


def hold(frame, weights):
    """Each candidate starts at 1 and holds fixed shares without rebalancing."""
    weights = np.atleast_2d(weights).astype(float)
    if weights.shape[1] != frame.shape[1] or (weights < 0).any() or not np.allclose(weights.sum(axis=1), 1):
        raise ValueError("Weights must be nonnegative and sum to 1.")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Holding periods must have complete finite returns.")
    growth = np.cumprod(1 + frame.to_numpy(), axis=0)
    wealth = growth @ weights.T
    previous = np.vstack([np.ones((1, len(weights))), wealth[:-1]])
    if (previous <= 0).any():
        raise ValueError("Portfolio has no value left to compute a subsequent daily return.")
    daily = wealth / previous - 1
    return daily, wealth


def scores(daily):
    mean = daily.mean(axis=0)
    vol = daily.std(axis=0, ddof=1)
    # Constant paths may contain rounding noise after division.
    zero = np.ptp(daily, axis=0) <= 1e-14
    return np.divide(mean, vol, out=np.full_like(mean, np.nan), where=~zero & (vol > 0))


def select_portfolio(train, validation):
    """Selection deliberately accepts no Final Test argument."""
    grid = coarse_grid()
    rows, refined = [], []
    fine_count = 0
    for group in groups:
        tr, _ = hold(train[list(group)], grid / 100)
        train_scores = scores(tr)
        if not np.isfinite(train_scores).any():
            rows.append({"Group": "+".join(group), "Passed": False,
                         "Status": "Train Sharpe undefined (zero volatility)"})
            continue
        best = int(np.nanargmax(train_scores))
        center = grid[best]
        vd, _ = hold(validation[list(group)], center / 100)
        benchmark, _ = hold(validation[list(group)], np.full(4, .25))
        val_score, base_score = scores(vd)[0], scores(benchmark)[0]
        passed = bool(np.isfinite(val_score) and np.isfinite(base_score) and val_score >= base_score)
        row = {"Group": "+".join(group), **{s: int(w) for s, w in zip(group, center)},
               "Train_Sharpe": train_scores[best], "Validation_Sharpe": val_score,
               "Benchmark_Validation_Sharpe": base_score, "Passed": passed,
               "Status": "passed" if passed else "below benchmark or undefined Sharpe"}
        rows.append(row)
        if not passed:
            continue
        fine = fine_grid(center)
        fine_count += len(fine)
        daily, _ = hold(validation[list(group)], fine / 100)
        values = scores(daily)
        train_fine, _ = hold(train[list(group)], fine / 100)
        train_fine_scores = scores(train_fine)
        for j, w in enumerate(fine):
            refined.append({"Group": "+".join(group), **dict(zip(group, w.tolist())),
                            "Train_Sharpe": train_fine_scores[j], "Validation_Sharpe": values[j],
                            "Benchmark_Validation_Sharpe": base_score,
                            "Passed": bool(np.isfinite(values[j]) and values[j] >= base_score)})
    coarse = pd.DataFrame(rows).reindex(columns=["Group"]+stocks+[
        "Train_Sharpe", "Validation_Sharpe", "Benchmark_Validation_Sharpe", "Passed", "Status"])
    fine = pd.DataFrame(refined).reindex(columns=["Group"]+stocks+[
        "Train_Sharpe", "Validation_Sharpe", "Benchmark_Validation_Sharpe", "Passed"])
    for table in (coarse, fine):
        table[stocks] = table[stocks].fillna(0)
    eligible = fine[fine.Passed.eq(True)]
    selected = None if eligible.empty else eligible.sort_values(
        "Validation_Sharpe", ascending=False, kind="stable").iloc[0].to_dict()
    return coarse, fine, selected, {"coarse_per_group": len(grid),
        "coarse_candidates": len(grid)*len(groups), "coarse_validation_passed": int(coarse.Passed.sum()),
        "fine_candidates": fine_count, "fine_validation_passed": len(eligible)}


def final_test(test, selected, initial):
    group = selected["Group"].split("+")
    weights = np.array([selected[s] for s in group]) / 100
    daily, wealth = hold(test[group], np.vstack([weights, np.full(4, .25)]))
    records, paths = [], []
    for j, name in enumerate(("Selected", "Equal_4")):
        score = scores(daily[:, j:j+1])[0]
        records.append({"Portfolio": name, "Start": test.index[0], "End": test.index[-1],
            "Days": len(test), "Cumulative_Return_Pct": (wealth[-1,j]-1)*100,
            "Daily_Volatility_Pct": daily[:,j].std(ddof=1)*100, "Daily_Sharpe": score,
            "Sharpe_Status": "defined" if np.isfinite(score) else "undefined: zero volatility"})
        asset_values = np.cumprod(1 + test[group].to_numpy(), axis=0) * (
            weights if j == 0 else np.full(4,.25))
        frame = pd.DataFrame({"Date": test.index, "Portfolio": name,
            "Return": daily[:,j], "Value": wealth[:,j]*initial})
        for i, stock in enumerate(group):
            frame[f"{stock}_End_Weight_Pct"] = asset_values[:,i]/wealth[:,j]*100
        paths.append(frame)
    return pd.DataFrame(records), pd.concat(paths, ignore_index=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--returns", type=Path, default=DATA_DIR / "daily_returns.csv")
    p.add_argument("--initial", type=float, default=100000)
    args = p.parse_args()
    if not np.isfinite(args.initial) or args.initial <= 0:
        p.error("initial must be positive and finite")
    raw = load_daily_returns(args.returns)
    # Apply one common-day mask to all six stocks before chronological splitting.
    missing = raw.isna().stack()
    missing = missing[missing].rename("Missing").reset_index()
    common = raw.dropna(subset=stocks)
    a, b = int(len(common)*.5), int(len(common)*.7)
    train, validation, test = common.iloc[:a], common.iloc[a:b], common.iloc[b:]
    if min(map(len, (train, validation, test))) < 2:
        p.error("Need at least two complete common days per split")
    DATA_DIR.mkdir(exist_ok=True, parents=True)
    REPORT_DIR.mkdir(exist_ok=True, parents=True)
    split_table = pd.DataFrame([{"Split": name,"Start": f.index[0],"End": f.index[-1],"Days":len(f)}
        for name,f in (("Train",train),("Validation",validation),("Final Test",test))])
    coarse, fine, locked, counts = select_portfolio(train, validation)
    def save(table, name):
        table.to_csv(DATA_DIR / name, index=False, encoding="utf-8-sig", float_format="%.10f", date_format="%Y-%m-%d")
    save(split_table, "sharpe_splits.csv")
    save(missing, "sharpe_missing_returns.csv")
    save(coarse, "sharpe_train_validation.csv")
    save(fine, "sharpe_refined_validation.csv")
    meta = {**counts, "input_sha256": hashlib.sha256(args.returns.read_bytes()).hexdigest(),
        "input": str(args.returns.resolve()), "common_days": len(common),
        "excluded_days": len(raw)-len(common), "risk_free": 0,
        "sharpe": "daily mean / sample standard deviation; not annualized",
        "holding": "buy and hold; weights drift; restart allocation at each split",
        "final_test_evaluations": 0, "initial": args.initial,
        "status": "no validation survivor; Final Test not evaluated"}
    if locked is not None:
        locked = {k: v.item() if isinstance(v,np.generic) else v for k,v in locked.items()}
        save(pd.DataFrame([locked]), "sharpe_locked_portfolio.csv")
        # Persist the choice before looking at holdout returns.
        summary, daily = final_test(test, locked, args.initial)
        save(summary, "sharpe_final_summary.csv")
        save(daily, "sharpe_final_daily.csv")
        os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".cache" / "matplotlib"))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(12,6))
        for name, frame in daily.groupby("Portfolio", sort=False):
            ax.plot([validation.index[-1]]+frame.Date.tolist(), [args.initial]+frame.Value.tolist(), label=name)
        ax.set(title="Final Test: buy and hold, before costs", xlabel="Date", ylabel="Portfolio value")
        ax.legend(); ax.grid(alpha=.25); fig.autofmt_xdate(); fig.tight_layout()
        fig.savefig(REPORT_DIR / "sharpe_final_test.png", dpi=160); plt.close(fig)
        meta.update(status="completed", locked=locked, final_test_evaluations=1)
        print(summary.to_string(index=False))
    (REPORT_DIR / "sharpe_run.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(split_table.to_string(index=False))
    print(json.dumps(counts)); print(meta["status"])
    print("CSV:", DATA_DIR); print("Reports:", REPORT_DIR)


if __name__ == "__main__":
    main()
