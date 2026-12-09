"""ขั้นที่ 1: ตรวจจับ regime ของตลาดด้วย K-Means (baseline) และ Gaussian HMM

รัน:  python code/regime_detection.py   (จากโฟลเดอร์ ml_regime หลังรัน data_check.py)

หลักกัน look-ahead
- standardize ด้วย mean/std ของช่วง train เท่านั้น
- fit K-Means และ HMM บน train เท่านั้น
- ช่วง test ใช้ filtered probability P(state_t | x_1..x_t) จาก forward algorithm ที่เขียนเอง
  ห้ามใช้ predict()/Viterbi กับ test เพราะ Viterbi ใช้ข้อมูลทั้งเส้น (รวมอนาคต)
- Viterbi ใช้ได้เฉพาะดูย้อนหลังบน train และติดป้ายว่า smoothed
"""
import warnings

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.stats import multivariate_normal
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from common import (config, ensure_dirs, load_daily_returns, load_investing_close,
                    split_of, trading_sessions)

FEATURES = ["spy_ret", "spy_vol21", "vix"]


# ---------------------------------------------------------------- features

def build_market_features() -> pd.DataFrame:
    """SPY log return, ความผันผวน 21 วันของ SPY (ต่อปี) และ VIX จัดวันให้ตรงกับ daily_returns.csv"""
    spy = load_investing_close(config.SPY_KEYWORD)
    vix = load_investing_close(config.VIX_KEYWORD)
    sessions = trading_sessions(min(spy.index.min(), vix.index.min()), max(spy.index.max(), vix.index.max()))
    spy, vix = spy[spy.index.isin(sessions)], vix[vix.index.isin(sessions)]  # ตัดแถวขยะวันตลาดปิด

    # คำนวณบนประวัติ SPY ทั้งหมดก่อน แล้วค่อยตัดช่วง จึงไม่เสียวันแรก ๆ ให้ rolling
    spy_ret = np.log(spy).diff()
    frame = pd.DataFrame({
        "spy_close": spy,
        "spy_ret": spy_ret,                                                        # log return รายวัน
        "spy_vol21": spy_ret.rolling(config.VOL_WINDOW).std() * np.sqrt(config.TRADING_DAYS),
        "vix": vix,
    })
    dates = load_daily_returns().index
    frame = frame.reindex(dates.intersection(frame.index)).dropna()             # ตัดแถวที่ rolling ยังไม่ครบ
    frame.index.name = "date"
    frame["split"] = split_of(frame.index)
    return frame[frame["split"] != "gap"]


# ---------------------------------------------------------------- HMM helpers

def n_parameters(n_states: int, n_features: int) -> int:
    """จำนวนพารามิเตอร์อิสระของ Gaussian HMM แบบ full covariance (ใช้คำนวณ BIC)"""
    start = n_states - 1
    transition = n_states * (n_states - 1)
    means = n_states * n_features
    covariances = n_states * n_features * (n_features + 1) // 2
    return start + transition + means + covariances


def forward_filter(model: GaussianHMM, X: np.ndarray):
    """Scaled forward algorithm: filtered probability P(state_t | x_1..x_t) ของทุกวัน

    alpha_t = normalize( (alpha_{t-1} @ A) * b_t ),  b_t = ความน่าจะเป็นของ x_t ในแต่ละ state
    ใช้เฉพาะข้อมูลถึงวัน t จึงไม่มี look-ahead คืนค่า (probabilities T x K, log-likelihood)
    """
    n = model.n_components
    log_b = np.column_stack([
        multivariate_normal(model.means_[k], model.covars_[k], allow_singular=True).logpdf(X)
        for k in range(n)
    ])
    probs = np.zeros((len(X), n))
    loglik = 0.0
    prior = model.startprob_
    for t in range(len(X)):
        shift = log_b[t].max()                       # กัน underflow ก่อน exp
        alpha = prior * np.exp(log_b[t] - shift)
        total = alpha.sum()
        probs[t] = alpha / total
        loglik += np.log(total) + shift
        prior = probs[t] @ model.transmat_           # ความน่าจะเป็นของ state วันถัดไป
    return probs, loglik


def fit_best_hmm(X_train: np.ndarray, n_states: int):
    """รัน HMM 10 seed เลือกรอบที่ log-likelihood บน train สูงสุด"""
    best, best_ll, best_seed, converged = None, -np.inf, None, None
    for seed in config.HMM_SEEDS:
        model = GaussianHMM(n_components=n_states, covariance_type=config.HMM_COVARIANCE,
                            n_iter=config.HMM_N_ITER, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model.fit(X_train)
                ll = model.score(X_train)
            except (ValueError, np.linalg.LinAlgError):
                continue
        if np.isfinite(ll) and ll > best_ll:
            best, best_ll, best_seed, converged = model, ll, seed, bool(model.monitor_.converged)
    if best is None:
        raise RuntimeError(f"HMM {n_states} state fit ไม่สำเร็จทุก seed")
    return best, best_ll, best_seed, converged


def order_by_volatility(state_vol_means) -> dict:
    """จับคู่ state ดิบ -> ลำดับ 0..K-1 เรียงตามความผันผวนเฉลี่ยจากน้อยไปมาก"""
    ranks = np.argsort(np.asarray(state_vol_means))
    return {int(raw): rank for rank, raw in enumerate(ranks)}


# ---------------------------------------------------------------- tables

def regime_stats(frame: pd.DataFrame, column: str, model_name: str, names: list) -> pd.DataFrame:
    rows = []
    for split in ("train", "test", "all"):
        part = frame if split == "all" else frame[frame["split"] == split]
        for name in names:
            sub = part[part[column] == name]
            n = len(sub)
            rows.append({
                "model": model_name, "split": split, "regime": name,
                "regime_en": config.REGIME_LABELS_EN[name], "days": n,
                "share_pct": 100 * n / len(part) if len(part) else np.nan,
                "mean_vix": sub["vix"].mean() if n else np.nan,
                "spy_vol_annual_pct": sub["spy_ret"].std() * np.sqrt(config.TRADING_DAYS) * 100 if n > 1 else np.nan,
                "spy_mean_return_annual_pct": sub["spy_ret"].mean() * config.TRADING_DAYS * 100 if n else np.nan,
                "spy_mean_return_daily_pct": sub["spy_ret"].mean() * 100 if n else np.nan,
            })
    return pd.DataFrame(rows)


def switches(labels: pd.Series) -> int:
    return int((labels != labels.shift()).iloc[1:].sum())


def regime_periods(frame: pd.DataFrame, column: str, model_name: str) -> pd.DataFrame:
    """แตก label รายวันเป็นช่วงต่อเนื่อง: วันเริ่ม วันจบ จำนวนวันซื้อขาย และอยู่ใน train/test"""
    labels = frame[column]
    run_id = (labels != labels.shift()).cumsum()
    rows = []
    for _, run in frame.groupby(run_id, sort=True):
        splits = run["split"].unique()
        rows.append({
            "model": model_name, "regime": run[column].iloc[0],
            "regime_en": config.REGIME_LABELS_EN[run[column].iloc[0]],
            "start": run.index[0].date(), "end": run.index[-1].date(), "trading_days": len(run),
            "split": splits[0] if len(splits) == 1 else "train→test",
            "spy_change_pct": 100 * (run["spy_close"].iloc[-1] / run["spy_close"].iloc[0] - 1),
            "max_vix": run["vix"].max(),
        })
    return pd.DataFrame(rows)


def first_stress_after(labels: pd.Series, start: pd.Timestamp, stress: str):
    """วันแรกตั้งแต่ start ที่โมเดลบอกว่าเครียด และ lag เป็นจำนวนวันซื้อขาย"""
    after = labels[labels.index >= start]
    hits = after[after == stress]
    if hits.empty:
        return None, None
    return hits.index[0], int(after.index.get_loc(hits.index[0]))


# ---------------------------------------------------------------- figures

def shade(ax, dates, labels, colors):
    """ระบายพื้นหลังตาม regime เป็นช่วงต่อเนื่อง"""
    edges = list(dates) + [dates[-1] + pd.Timedelta(days=1)]
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            ax.axvspan(edges[start], edges[i], color=colors[labels[start]], alpha=0.28, linewidth=0)
            start = i


def short_range(start, end) -> str:
    """เช่น 10 Feb – 25 Mar 2022 หรือ 3 Apr – 12 May 2025"""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    left = f"{start.day} {start:%b}" if start.year == end.year else f"{start.day} {start:%b %Y}"
    return f"{left} – {end.day} {end:%b %Y}"


def plot_timeline(frame, names, path, stress_periods=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    test_start = frame.index[frame["split"] == "test"][0]
    fig, axes = plt.subplots(2, 1, figsize=(15, 8.5), sharex=True)
    panels = (("kmeans_regime", f"K-Means (k={config.KMEANS_K}, baseline)"),
              ("hmm_regime", "Gaussian HMM, filtered probability (no look-ahead)"))
    for ax, (column, title) in zip(axes, panels):
        model_names = sorted(frame[column].unique(), key=lambda n: config.REGIME_NAMES[max(config.REGIME_NAMES)].index(n))
        shade(ax, frame.index, frame[column].to_numpy(), config.REGIME_COLORS)
        ax.plot(frame.index, frame["spy_close"], color="#191919", linewidth=1.1)
        ax.axvline(test_start, color="#191919", linestyle="--", linewidth=1)
        ax.text(test_start, ax.get_ylim()[1], "  test →", va="top", fontsize=9)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel("SPY close (USD)")
        ax.grid(alpha=0.2)
        handles = [Patch(color=config.REGIME_COLORS[n], alpha=0.5, label=config.REGIME_LABELS_EN[n])
                   for n in model_names]
        ax.legend(handles=handles, loc="upper left", fontsize=9, frameon=False, ncol=len(handles))
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
        ax.xaxis.set_minor_locator(mdates.MonthLocator())
        ax.tick_params(axis="x", labelbottom=True, labelsize=8.5)
        ax.grid(alpha=0.25, which="major", axis="x")

    # ป้ายวันเริ่ม-จบของช่วงเครียดหลัก (HMM) ใต้ราคา SPY
    if stress_periods is not None and len(stress_periods):
        ax = axes[1]
        low = frame["spy_close"].min()
        ax.set_ylim(low - 0.6 * (frame["spy_close"].max() - low), ax.get_ylim()[1])
        y_text = ax.get_ylim()[0]
        for i, (_, p) in enumerate(stress_periods.iterrows()):
            mid = pd.Timestamp(p["start"]) + (pd.Timestamp(p["end"]) - pd.Timestamp(p["start"])) / 2
            ax.annotate(f"Stress\n{short_range(p['start'], p['end'])}\n{p['trading_days']} days",
                        (mid, y_text), xytext=(0, 4 + 36 * (i % 2)), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.5, color="#a01818",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    fig.suptitle(f"Market regimes from SPY return, SPY {config.VOL_WINDOW}-day volatility and VIX | "
                 f"train to {config.TRAIN_END}, test from {config.TEST_START}", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_probabilities(frame, names, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(14, 3.8))
    bottom = np.zeros(len(frame))
    for name in names:
        values = frame[f"p_{name}"].to_numpy()
        ax.fill_between(frame.index, bottom, bottom + values, color=config.REGIME_COLORS[name],
                        alpha=0.75, linewidth=0, label=config.REGIME_LABELS_EN[name], step="post")
        bottom += values
    test_start = frame.index[frame["split"] == "test"][0]
    ax.axvline(test_start, color="#191919", linestyle="--", linewidth=1)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Filtered probability")
    ax.set_title("HMM filtered regime probabilities P(regime_t | data up to t)", loc="left", fontsize=11)
    ax.legend(loc="upper left", ncol=len(names), fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    ensure_dirs()
    frame = build_market_features()
    frame.to_csv(config.DATA_OUT / "market_features.csv", encoding="utf-8-sig", float_format="%.8f")
    train_mask = (frame["split"] == "train").to_numpy()
    print(f"Features: {FEATURES} | {len(frame)} วัน ({frame.index[0].date()} ถึง {frame.index[-1].date()})")
    print(f"Train {train_mask.sum()} วัน | Test {(~train_mask).sum()} วัน")

    scaler = StandardScaler().fit(frame.loc[train_mask, FEATURES])   # mean/std จาก train เท่านั้น
    X = scaler.transform(frame[FEATURES])
    X_train = X[train_mask]
    vol_col = FEATURES.index("spy_vol21")

    # ---- Baseline: K-Means บน train แล้วจัดกลุ่มทีละวัน (ไม่ใช้ข้อมูลวันอื่น จึงไม่มี look-ahead)
    kmeans = KMeans(n_clusters=config.KMEANS_K, random_state=config.SEED, n_init=10).fit(X_train)
    k_order = order_by_volatility(kmeans.cluster_centers_[:, vol_col])
    k_names = config.REGIME_NAMES[config.KMEANS_K]
    frame["kmeans_id"] = [k_order[c] for c in kmeans.predict(X)]
    frame["kmeans_regime"] = [k_names[i] for i in frame["kmeans_id"]]

    # ---- Gaussian HMM: 2/3/4 state, 10 seed ต่อค่า
    fits, rows = {}, []
    for n in config.HMM_STATES:
        model, ll, seed, converged = fit_best_hmm(X_train, n)
        smoothed = model.predict(X_train)                          # Viterbi บน train เท่านั้น
        shares = np.bincount(smoothed, minlength=n) / len(smoothed)
        order = order_by_volatility(model.means_[:, vol_col])
        ordered = [shares[raw] for raw, _ in sorted(order.items(), key=lambda kv: kv[1])]
        k = n_parameters(n, X.shape[1])
        bic = -2 * ll + k * np.log(len(X_train))
        fits[n] = (model, order)
        rows.append({"n_states": n, "best_seed": seed, "converged": converged, "log_likelihood": ll,
                     "n_params": k, "BIC": bic, "AIC": -2 * ll + 2 * k,
                     "train_share_pct": " / ".join(f"{name} {100 * s:.1f}" for name, s in zip(config.REGIME_NAMES[n], ordered)),
                     "min_share_pct": 100 * min(shares), "every_regime_ge_5pct": bool(min(shares) >= config.MIN_REGIME_SHARE)})
        print(f"HMM {n} state: seed {seed}, log-likelihood {ll:.1f}, BIC {bic:.1f}, regime เล็กสุด {100 * min(shares):.1f}%")
    bic_table = pd.DataFrame(rows)

    # เลือกจำนวน regime: BIC ต่ำสุด และทุก regime >= 5% ถ้าไม่ผ่านถอยไปจำนวนน้อยกว่า
    by_bic = int(bic_table.loc[bic_table["BIC"].idxmin(), "n_states"])
    chosen, reason = by_bic, f"BIC ต่ำสุดที่ {by_bic} state และทุก regime มีวัน >= {100 * config.MIN_REGIME_SHARE:.0f}%"
    passes = bic_table.set_index("n_states")["every_regime_ge_5pct"]
    if not passes[by_bic]:
        smaller = [n for n in sorted(config.HMM_STATES) if n < by_bic and passes[n]]
        if not smaller:
            raise RuntimeError("ไม่มีจำนวน state ที่ผ่านเกณฑ์ 5%")
        chosen = smaller[-1]
        reason = (f"BIC ต่ำสุดที่ {by_bic} state แต่มี regime ที่มีวันไม่ถึง {100 * config.MIN_REGIME_SHARE:.0f}% "
                  f"(ประมาณค่าไม่เสถียร) จึงเลือก {chosen} state ซึ่งเป็นค่าน้อยกว่าที่ผ่านเกณฑ์")
    bic_table["chosen"] = bic_table["n_states"] == chosen
    bic_table["reason"] = np.where(bic_table["chosen"], reason, "")
    print("เลือก:", reason)

    model, order = fits[chosen]
    names = config.REGIME_NAMES[chosen]
    raw_by_rank = [raw for raw, _ in sorted(order.items(), key=lambda kv: kv[1])]

    # ---- filtered probability ต่อเนื่องจาก train ถึง test ด้วยพารามิเตอร์จาก train
    probs, _ = forward_filter(model, X)
    # ตรวจ forward algorithm: log-likelihood และวันสุดท้ายของ train ต้องตรงกับ hmmlearn
    train_probs, train_ll = forward_filter(model, X_train)
    assert np.isclose(train_ll, model.score(X_train), rtol=1e-6), "forward algorithm ไม่ตรงกับ hmmlearn"
    assert np.allclose(train_probs[-1], model.predict_proba(X_train)[-1], atol=1e-6), "filtered วันสุดท้ายไม่ตรง smoothed"
    for rank, raw in enumerate(raw_by_rank):
        frame[f"p_{names[rank]}"] = probs[:, raw]
    frame["hmm_id"] = [order[int(raw)] for raw in probs.argmax(axis=1)]
    frame["hmm_regime"] = [names[i] for i in frame["hmm_id"]]
    smoothed = model.predict(X_train)
    frame["hmm_regime_smoothed_train_only"] = pd.Series(
        [names[order[int(s)]] for s in smoothed], index=frame.index[train_mask])

    # ---- data/regimes.csv
    out_cols = ["split", "kmeans_regime", "hmm_regime"] + [f"p_{n}" for n in names] + ["hmm_regime_smoothed_train_only"]
    frame[out_cols].to_csv(config.DATA_OUT / "regimes.csv", encoding="utf-8-sig", float_format="%.6f")

    # ---- ตาราง
    bic_table.to_csv(config.TABLE_DIR / "hmm_bic.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    A = model.transmat_[np.ix_(raw_by_rank, raw_by_rank)]
    trans = pd.DataFrame(A, index=[f"จาก {n}" for n in names], columns=[f"ไป {n}" for n in names])
    trans["ระยะเวลาเฉลี่ย_วัน"] = 1 / (1 - np.diag(A))
    trans.to_csv(config.TABLE_DIR / "hmm_transition_matrix.csv", encoding="utf-8-sig", float_format="%.4f")

    means = scaler.inverse_transform(model.means_[raw_by_rank])
    profile = pd.DataFrame(means, columns=FEATURES, index=names)
    profile["spy_ret"] *= 100
    profile["spy_vol21"] *= 100
    profile.columns = ["mean_spy_log_return_daily_pct", "mean_spy_vol21_annual_pct", "mean_vix"]
    profile.to_csv(config.TABLE_DIR / "hmm_state_means.csv", encoding="utf-8-sig", float_format="%.4f")

    stats = pd.concat([regime_stats(frame, "kmeans_regime", "K-Means", k_names),
                       regime_stats(frame, "hmm_regime", "HMM filtered", names)], ignore_index=True)
    stats.to_csv(config.TABLE_DIR / "regime_stats.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    switch_rows = []
    for split in ("train", "test"):
        part = frame[frame["split"] == split]
        for model_name, column in (("K-Means", "kmeans_regime"), ("HMM filtered", "hmm_regime")):
            s = switches(part[column])
            switch_rows.append({"model": model_name, "split": split, "days": len(part), "switches": s,
                                "avg_days_per_spell": len(part) / (s + 1)})
    pd.DataFrame(switch_rows).to_csv(config.TABLE_DIR / "regime_switches.csv", index=False,
                                     encoding="utf-8-sig", float_format="%.2f")

    # ---- sanity check
    stress = names[-1]
    sanity = []
    year = frame[frame.index.year == config.SANITY_YEAR]
    for model_name, column in (("K-Means", "kmeans_regime"), ("HMM filtered", "hmm_regime")):
        shares = year[column].value_counts(normalize=True)
        calm_share = shares.get(names[0] if column == "hmm_regime" else k_names[0], 0)
        sanity.append({"check": f"ปี {config.SANITY_YEAR} ควรเป็น ปกติ/เครียด", "model": model_name,
                       "result": ", ".join(f"{k} {100 * v:.0f}%" for k, v in shares.items()),
                       "passed": bool(calm_share < 0.5)})
    event = pd.Timestamp(config.STRESS_EVENT_START)
    before = frame[frame.index < event]
    peak_date = before["spy_close"].loc[event - pd.Timedelta(days=90):].idxmax()
    for model_name, column in (("K-Means", "kmeans_regime"), ("HMM filtered", "hmm_regime")):
        stress_name = stress if column == "hmm_regime" else k_names[-1]
        hit, lag = first_stress_after(frame[column], event, stress_name)
        hit_peak, lag_peak = first_stress_after(frame[column], peak_date, stress_name)
        sanity.append({
            "check": f"ร่วงต้น เม.ย. 2025: เริ่มร่วงแรง {event.date()} (จุดสูงสุดก่อนหน้า {peak_date.date()})",
            "model": model_name,
            "result": (f"เป็นเครียดครั้งแรก {hit.date()} ช้ากว่าวันเริ่มร่วงแรง {lag} วันซื้อขาย; "
                       f"ช้ากว่าจุดสูงสุด {lag_peak} วันซื้อขาย") if hit is not None else "ไม่เคยเป็นเครียดหลังเหตุการณ์",
            "passed": bool(hit is not None and lag <= 5),
        })
    sanity_table = pd.DataFrame(sanity)
    sanity_table.to_csv(config.TABLE_DIR / "sanity_check.csv", index=False, encoding="utf-8-sig")

    # ---- ช่วงเวลาของแต่ละ regime (วันเริ่ม-วันจบ)
    periods = pd.concat([regime_periods(frame, "hmm_regime", "HMM filtered"),
                         regime_periods(frame, "kmeans_regime", "K-Means")], ignore_index=True)
    periods.to_csv(config.TABLE_DIR / "regime_periods.csv", index=False, encoding="utf-8-sig", float_format="%.2f")
    hmm_periods = periods[periods["model"] == "HMM filtered"]
    main_periods = hmm_periods[hmm_periods["trading_days"] >= config.MIN_PERIOD_DAYS]
    main_periods.to_csv(config.TABLE_DIR / "regime_periods_hmm_main.csv", index=False,
                        encoding="utf-8-sig", float_format="%.2f")

    # ---- กราฟ
    plot_timeline(frame, names, config.FIG_DIR / "regime_timeline.png",
                  main_periods[main_periods["regime"] == stress])
    plot_probabilities(frame, names, config.FIG_DIR / "hmm_filtered_probabilities.png")

    print("\nTransition matrix (HMM):\n", trans.round(3).to_string())
    print("\nค่าเฉลี่ยแต่ละ regime (HMM):\n", profile.round(3).to_string())
    print("\nSanity check:")
    for _, r in sanity_table.iterrows():
        print(f"  [{'ผ่าน' if r['passed'] else 'ไม่ผ่าน'}] {r['model']}: {r['check']} -> {r['result']}")
    print("\nบันทึก data/market_features.csv, data/regimes.csv, reports/tables/*.csv, reports/figures/*.png")


if __name__ == "__main__":
    main()
