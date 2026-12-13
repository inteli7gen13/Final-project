"""Train/validation selection followed by one holdout buy-and-hold backtest."""

import argparse
import hashlib
from itertools import product
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import (
    DATA_DIR, REPORT_DIR, PROJECT_DIR, groups, growth_from_log, portable_path, stocks,
)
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
    """Each candidate starts at 1 and holds fixed shares without rebalancing.

    Stock value = exp(cumsum(log return)); portfolio wealth = weighted sum of
    stock values; daily portfolio log return = ln(wealth_t / wealth_{t-1}).
    """
    weights = np.atleast_2d(weights).astype(float)
    if weights.shape[1] != frame.shape[1] or (weights < 0).any() or not np.allclose(weights.sum(axis=1), 1):
        raise ValueError("Weights must be nonnegative and sum to 1.")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Holding periods must have complete finite returns.")
    growth = growth_from_log(frame.to_numpy(), axis=0)
    wealth = growth @ weights.T
    previous = np.vstack([np.ones((1, len(weights))), wealth[:-1]])
    if (previous <= 0).any():
        raise ValueError("Portfolio has no value left to compute a subsequent daily return.")
    daily = np.log(wealth / previous)
    return daily, wealth


def scores(daily):
    mean = daily.mean(axis=0)
    vol = daily.std(axis=0, ddof=1)
    # Constant paths may contain rounding noise after division.
    zero = np.ptp(daily, axis=0) <= 1e-14
    return np.divide(mean, vol, out=np.full_like(mean, np.nan), where=~zero & (vol > 0))


def select_portfolio(train, validation):
    """Keep the top five Train allocations per group; never inspect Final Test."""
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
        valid = np.flatnonzero(np.isfinite(train_scores))
        best_indices = valid[np.argsort(-train_scores[valid], kind="stable")[:5]]
        benchmark, _ = hold(validation[list(group)], np.full(4, .25))
        base_score = scores(benchmark)[0]
        # Fine neighborhoods may overlap: evaluate each allocation once per group.
        fine_sources = {}
        for rank, best in enumerate(best_indices, start=1):
            center = grid[best]
            vd, _ = hold(validation[list(group)], center / 100)
            val_score = scores(vd)[0]
            passed = bool(np.isfinite(val_score) and np.isfinite(base_score) and val_score >= base_score)
            rows.append({"Group": "+".join(group), "Train_Rank": rank,
                **{s: int(w) for s, w in zip(group, center)},
                "Train_Sharpe": train_scores[best], "Validation_Sharpe": val_score,
                "Benchmark_Validation_Sharpe": base_score, "Passed": passed,
                "Status": "passed" if passed else "below benchmark or undefined Sharpe"})
            if passed:
                for weights in fine_grid(center):
                    fine_sources.setdefault(tuple(weights.tolist()), []).append(rank)
        if not fine_sources:
            continue
        fine = np.array(sorted(fine_sources), dtype=int)
        fine_count += len(fine)
        daily, _ = hold(validation[list(group)], fine / 100)
        values = scores(daily)
        train_fine, _ = hold(train[list(group)], fine / 100)
        train_fine_scores = scores(train_fine)
        for j, w in enumerate(fine):
            refined.append({"Group": "+".join(group), **dict(zip(group, w.tolist())),
                            "Source_Train_Ranks": ",".join(map(str, fine_sources[tuple(w.tolist())])),
                            "Train_Sharpe": train_fine_scores[j], "Validation_Sharpe": values[j],
                            "Benchmark_Validation_Sharpe": base_score,
                            "Passed": bool(np.isfinite(values[j]) and values[j] >= base_score)})
    coarse = pd.DataFrame(rows).reindex(columns=["Group", "Train_Rank"]+stocks+[
        "Train_Sharpe", "Validation_Sharpe", "Benchmark_Validation_Sharpe", "Passed", "Status"])
    fine = pd.DataFrame(refined).reindex(columns=["Group", "Source_Train_Ranks"]+stocks+[
        "Train_Sharpe", "Validation_Sharpe", "Benchmark_Validation_Sharpe", "Passed"])
    for table in (coarse, fine):
        table[stocks] = table[stocks].fillna(0)
    eligible = fine[fine.Passed.eq(True)]
    best = lock_portfolios(fine, count=1)
    selected = best[0] if best else None
    return coarse, fine, selected, {"coarse_per_group": len(grid),
        "train_top_per_group": 5, "validation_candidates": int(coarse.Train_Rank.notna().sum()),
        "coarse_candidates": len(grid)*len(groups), "coarse_validation_passed": int(coarse.Passed.sum()),
        "fine_candidates": fine_count, "fine_validation_passed": len(eligible)}


def lock_portfolios(fine, count=3):
    """Keep the best eligible allocation per stock group, then rank groups on Validation."""
    eligible = fine[fine.Passed.eq(True) & np.isfinite(fine.Validation_Sharpe)]
    ranked = (eligible.sort_values("Validation_Sharpe", ascending=False, kind="stable")
              .drop_duplicates("Group").head(count).copy())
    ranked.insert(0, "Validation_Rank", range(1, len(ranked) + 1))
    return ranked.to_dict("records")


def final_test_many(test, locked, initial):
    """Evaluate each locked allocation once against its own equal-weight benchmark."""
    summaries, paths = [], []
    for selected in locked:
        summary, daily = final_test(test, selected, initial)
        for table in (summary, daily):
            table.insert(0, "Validation_Rank", selected["Validation_Rank"])
            table.insert(1, "Group", selected["Group"])
        summaries.append(summary)
        paths.append(daily)
    return pd.concat(summaries, ignore_index=True), pd.concat(paths, ignore_index=True)


def sharpe_gap_limit(sr_a, n_a, sr_b, n_b, z=2.0):
    """z x standard error of the difference of two independent daily Sharpe ratios.

    SE of one Sharpe ratio for iid returns (Lo 2002): sqrt((1 + SR^2 / 2) / n).
    """
    return z * np.sqrt((1 + .5 * sr_a**2) / n_a + (1 + .5 * sr_b**2) / n_b)


def sharpe_stability(summary, locked, n_validation, z=2.0, max_gap=None):
    """Check, after locking, that Final Test Sharpe stays close to Validation Sharpe.

    This is a report-only rule: it never changes which portfolios were locked,
    because using Final Test to choose would leak holdout data into selection.
    The gap limit is a fixed number when max_gap is given, otherwise z x SE.
    """
    out = summary.copy()
    for col in ("Validation_Sharpe", "Sharpe_Gap", "Sharpe_Gap_Limit"):
        out[col] = np.nan
    out["Sharpe_Stable"] = pd.Series(pd.NA, index=out.index, dtype="boolean")
    val = {r["Validation_Rank"]: r["Validation_Sharpe"] for r in locked}
    for i, row in out[out.Portfolio.eq("Selected")].iterrows():
        sr_v, sr_t = val[row.Validation_Rank], row.Daily_Sharpe
        if not (np.isfinite(sr_v) and np.isfinite(sr_t)):
            continue
        limit = max_gap if max_gap is not None else sharpe_gap_limit(sr_v, n_validation, sr_t, row.Days, z)
        out.loc[i, ["Validation_Sharpe", "Sharpe_Gap", "Sharpe_Gap_Limit"]] = [sr_v, sr_t - sr_v, limit]
        out.loc[i, "Sharpe_Stable"] = bool(abs(sr_t - sr_v) <= limit)
    return out


def final_test(test, selected, initial):
    group = selected["Group"].split("+")
    weights = np.array([selected[s] for s in group]) / 100
    daily, wealth = hold(test[group], np.vstack([weights, np.full(4, .25)]))
    records, paths = [], []
    for j, name in enumerate(("Selected", "Equal_4")):
        score = scores(daily[:, j:j+1])[0]
        records.append({"Portfolio": name, "Start": test.index[0], "End": test.index[-1],
            "Days": len(test), "Cumulative_Return_Pct": np.expm1(daily[:,j].sum())*100,
            "Daily_Volatility_Pct": daily[:,j].std(ddof=1)*100, "Daily_Sharpe": score,
            "Sharpe_Status": "defined" if np.isfinite(score) else "undefined: zero volatility"})
        asset_values = growth_from_log(test[group].to_numpy(), axis=0) * (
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
    p.add_argument("--stability-z", type=float, default=2.0,
                   help="Sharpe stability: allowed |Test - Validation| gap in standard errors")
    p.add_argument("--max-sharpe-gap", type=float, default=None,
                   help="fixed allowed |Test - Validation| daily Sharpe gap; overrides --stability-z")
    args = p.parse_args()
    if not np.isfinite(args.initial) or args.initial <= 0:
        p.error("initial must be positive and finite")
    if not args.stability_z > 0 or (args.max_sharpe_gap is not None and not args.max_sharpe_gap >= 0):
        p.error("stability-z must be positive and max-sharpe-gap nonnegative")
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
    coarse, fine, _, counts = select_portfolio(train, validation)
    locked = lock_portfolios(fine, count=3)
    def save(table, name):
        table.to_csv(DATA_DIR / name, index=False, encoding="utf-8-sig", float_format="%.10f", date_format="%Y-%m-%d")
    save(split_table, "sharpe_splits.csv")
    save(missing, "sharpe_missing_returns.csv")
    save(coarse, "sharpe_train_validation.csv")
    save(fine, "sharpe_refined_validation.csv")
    meta = {**counts, "input_sha256": hashlib.sha256(args.returns.read_bytes()).hexdigest(),
        "input": portable_path(args.returns), "common_days": len(common),
        "excluded_days": len(raw)-len(common), "risk_free": 0,
        "return_type": "log return; portfolio daily = ln(wealth_t / wealth_t-1)",
        "sharpe": "daily mean / sample standard deviation of log returns; not annualized",
        "holding": "buy and hold; weights drift; restart allocation at each split",
        "final_test_evaluations": 0, "final_portfolios_requested": 3,
        "final_portfolios_evaluated": 0, "initial": args.initial,
        "sharpe_stability_rule": (f"|Test - Validation daily Sharpe| <= {args.max_sharpe_gap}"
            if args.max_sharpe_gap is not None else
            f"|Test - Validation daily Sharpe| <= {args.stability_z:g} x SE (Lo 2002, iid)")
            + "; checked after locking, does not affect selection",
        "status": "no validation survivor; Final Test not evaluated"}
    if locked:
        locked = [{k: v.item() if isinstance(v,np.generic) else v for k,v in row.items()}
                  for row in locked]
        save(pd.DataFrame(locked), "sharpe_locked_portfolio.csv")
        # Persist the choice before looking at holdout returns.
        summary, daily = final_test_many(test, locked, args.initial)
        # Report-only rule, applied after locking: never feeds back into selection.
        summary = sharpe_stability(summary, locked, len(validation),
                                   args.stability_z, args.max_sharpe_gap)
        save(summary, "sharpe_final_summary.csv")
        save(daily, "sharpe_final_daily.csv")
        os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".cache" / "matplotlib"))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(locked), 1, figsize=(12, 4*len(locked)),
                                 sharex=True, sharey=True, squeeze=False)
        for ax, selected in zip(axes.flat, locked):
            rank = selected["Validation_Rank"]
            subset = daily[daily.Validation_Rank == rank]
            for name, frame in subset.groupby("Portfolio", sort=False):
                ax.plot([validation.index[-1]]+frame.Date.tolist(),
                        [args.initial]+frame.Value.tolist(), label=name)
            weights = ", ".join(f"{s} {selected[s]:g}%" for s in stocks if selected[s] > 0)
            ax.set(title=f"Validation rank {rank}: {weights}", ylabel="Portfolio value")
            ax.legend(); ax.grid(alpha=.25)
        axes[-1, 0].set_xlabel("Date")
        fig.suptitle("Final Test: top Validation portfolios | buy and hold | before costs")
        fig.autofmt_xdate(); fig.tight_layout()
        fig.savefig(REPORT_DIR / "sharpe_final_test.png", dpi=160); plt.close(fig)
        meta.update(status="completed", locked=locked, final_test_evaluations=1,
                    final_portfolios_evaluated=len(locked))
        print(summary.to_string(index=False))
    (REPORT_DIR / "sharpe_run.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(split_table.to_string(index=False))
    print(json.dumps(counts)); print(meta["status"])
    print("CSV:", DATA_DIR); print("Reports:", REPORT_DIR)


if __name__ == "__main__":
    main()
