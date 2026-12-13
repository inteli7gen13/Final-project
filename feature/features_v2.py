"""
สร้าง feature สำหรับ ML: หุ้น 6 ตัว + SPY + macro 6 ตัว (ไฟล์จาก Investing.com รายวัน)

วิธีใช้:  python features_v2.py [โฟลเดอร์ที่มีไฟล์ CSV ทั้ง 13 ไฟล์] [--out PATH]
ผลลัพธ์:  <folder>/ml_features_6stocks.csv  (1 แถว = 1 วัน x 1 หุ้น)

หมายเลข [P1]..[P12], [T13]..[T18], [M1]..[M6] ตรงกับหัวข้อในโน้ต
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

STOCKS = ["KO", "JNJ", "DUK", "WM", "WMT", "KHC"]
DEFAULT_FOLDER = Path(__file__).resolve().parent


# ---------- อ่านไฟล์ ----------
def num(s):
    s = str(s).replace(",", "").strip()
    if s in ("", "nan", "-"):
        return np.nan
    mult = {"K": 1e3, "M": 1e6, "B": 1e9}
    return float(s[:-1]) * mult[s[-1]] if s[-1] in mult else float(s)


def has(*words):
    return lambda name: all(w in name for w in words)


def _has_volume_column(columns) -> bool:
    return any(("ปริมาณ" in str(c)) or (str(c).strip().lower() in ("vol.", "vol", "volume")) for c in columns)


def load(folder: Path, pattern) -> pd.DataFrame:
    hits = sorted(p for p in Path(folder).glob("*.csv") if pattern(p.name))
    if len(hits) != 1:
        raise FileNotFoundError(f"หาไฟล์ไม่เจอหรือเจอมากกว่า 1 ไฟล์ใน {folder}: {[h.name for h in hits]}")
    d = pd.read_csv(hits[0], encoding="utf-8-sig")
    cols = ["date", "close", "open", "high", "low"] + (["volume"] if _has_volume_column(d.columns) else []) + ["pct"]
    if len(d.columns) != len(cols):
        raise ValueError(f"โครงสร้างคอลัมน์ของ {hits[0].name} ไม่ตรงกับที่คาด ({len(d.columns)} vs {len(cols)}): {list(d.columns)}")
    d.columns = cols
    d["date"] = pd.to_datetime(d["date"], format="%m/%d/%Y")
    for c in cols[1:-1]:
        d[c] = d[c].map(num)
    return d.drop(columns="pct").drop_duplicates("date").set_index("date").sort_index()


def trading_sessions(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """วันซื้อขายจริงของ NYSE (XNYS) เพื่อตัดแถววันหยุดที่หลุดมาในไฟล์ Investing.com"""
    import exchange_calendars as xc

    sessions = pd.DatetimeIndex(xc.get_calendar("XNYS").sessions_in_range(start, end))
    return sessions.tz_localize(None) if sessions.tz is not None else sessions


def build_features(folder: Path) -> tuple[pd.DataFrame, list[str]]:
    stocks = {t: load(folder, has("หุ้น", f" {t}.csv")) for t in STOCKS}
    spy = load(folder, has("SPY"))
    macro_raw = {
        "us10y": load(folder, has("10 ปี")),
        "us2y":  load(folder, has("2 ปี")),
        "vix":   load(folder, has("Volatility")),
        "dxy":   load(folder, has("Dollar")),
        "oil":   load(folder, has("WTI")),
        "gold":  load(folder, has("ทองคำ")),
    }

    # ใช้วันทำการของตลาดหุ้นสหรัฐฯ (XNYS) ที่หุ้นทั้ง 6 ตัวและ SPY มีข้อมูลครบ
    days = stocks[STOCKS[0]].index
    for t in STOCKS[1:]:
        days = days.intersection(stocks[t].index)
    days = days.intersection(spy.index)
    sessions = trading_sessions(days.min(), days.max())
    days = days.intersection(sessions)

    stocks = {t: d.loc[days] for t, d in stocks.items()}
    spy = spy.loc[days]

    # macro: ตัดแถววันหยุดก่อน แล้วจัดวันที่ให้ตรงกับวันตลาดหุ้น (ffill ไม่เกิน 5 วัน ไม่ใช้ข้อมูลอนาคต)
    macro_series = {}
    for k, v in macro_raw.items():
        v_sessions = trading_sessions(v.index.min(), max(v.index.max(), days.max()))
        cleaned = v["close"].loc[v.index.isin(v_sessions)]
        macro_series[k] = cleaned.reindex(cleaned.index.union(days)).ffill(limit=5).loc[days]
    macro = pd.DataFrame(macro_series)

    rets = pd.DataFrame({t: d["close"].pct_change() for t, d in stocks.items()})
    spy_r = spy["close"].pct_change()

    # ---------- Macro features (เหมือนกันทุกหุ้นในวันเดียวกัน) ----------
    M = pd.DataFrame(index=days)
    M["m1_us10y_level"]   = macro.us10y                        # [M1] ระดับดอกเบี้ย 10 ปี
    M["m1_us10y_chg_20d"] = macro.us10y.diff(20)               # [M1] ดอกเบี้ยเปลี่ยนกี่จุดใน 20 วัน (ใช้ผลต่าง ไม่ใช่ %)
    M["m2_curve_10y_2y"]  = macro.us10y - macro.us2y           # [M2] yield curve ติดลบ = สัญญาณเตือน
    M["m3_vix_level"]     = macro.vix                          # [M3] ดัชนีความกลัว
    M["m3_vix_chg_5d"]    = macro.vix.diff(5)
    M["m4_dxy_ret_20d"]   = macro.dxy.pct_change(20)           # [M4] ดอลลาร์แข็งขึ้นแค่ไหน
    M["m5_oil_ret_20d"]   = macro.oil.pct_change(20)           # [M5] น้ำมันขึ้นแค่ไหน
    M["m6_gold_ret_20d"]  = macro.gold.pct_change(20)          # [M6] ทองขึ้นแค่ไหน
    M["spy_vol_20d"]      = np.log(spy["close"]).diff().rolling(20).std() * np.sqrt(252)  # ความผันผวนตลาด (ประกอบ regime)

    # ---------- Features ต่อหุ้น ----------
    out = []
    for t, d in stocks.items():
        c, o, h, l, v = d.close, d.open, d.high, d.low, d.volume
        r = c.pct_change()
        lr = np.log(c).diff()
        f = pd.DataFrame(index=days)

        # [P1] ผลตอบแทนย้อนหลัง 1 วัน, 1 สัปดาห์, 1 เดือน, 3 เดือน
        f["p1_ret_1d"] = r
        for w in (5, 20, 60):
            f[f"p1_ret_{w}d"] = c.pct_change(w)
        # [P2] ความผันผวนย้อนหลังแต่ละช่วง (ต่อปี)
        for w in (5, 20, 60):
            f[f"p2_vol_{w}d"] = lr.rolling(w).std() * np.sqrt(252)
        # [P3] ความผันผวนช่วงสั้นเทียบช่วงยาว (>1 = แกว่งผิดปกติ)
        f["p3_vol_ratio_5_60"] = f.p2_vol_5d / f.p2_vol_60d.replace(0, np.nan)
        # [P4] ความผันผวนแบบ EWMA (lambda 0.94)
        f["p4_ewma_vol"] = np.sqrt((lr ** 2).ewm(alpha=0.06).mean() * 252)
        # [P5] ความผันผวนเฉพาะวันที่ราคาลง
        f["p5_downside_vol_20d"] = lr.clip(upper=0).rolling(20).std() * np.sqrt(252)
        # [P6] ความผันผวนจากราคาสูงสุด-ต่ำสุด (Parkinson)
        f["p6_parkinson_vol_20d"] = np.sqrt((np.log(h / l) ** 2).rolling(20).mean() / (4 * np.log(2)) * 252)
        # [P7] ช่วงราคาสูงสุด-ต่ำสุดในวัน
        f["p7_hl_range"] = (h - l) / c
        # [P8] ราคาเปิดกระโดดจากราคาปิดเมื่อวาน
        f["p8_gap"] = o / c.shift() - 1
        # [P9] volume วันนี้เทียบกับ 20 วันที่ผ่านมา (z-score)
        f["p9_volume_z_20d"] = (v - v.rolling(20).mean()) / v.rolling(20).std().replace(0, np.nan)
        # [P10] volume ช่วง 5 วันเทียบ 20 วัน
        f["p10_volume_ratio_5_20"] = v.rolling(5).mean() / v.rolling(20).mean().replace(0, np.nan)
        # [P11] correlation เฉลี่ยกับหุ้นอีก 5 ตัว (60 วัน)
        others = [x for x in STOCKS if x != t]
        f["p11_avg_corr_60d"] = pd.concat([rets[t].rolling(60).corr(rets[x]) for x in others], axis=1).mean(axis=1)
        # [P12] correlation กับ S&P 500 (60 วัน)
        f["p12_corr_spy_60d"] = rets[t].rolling(60).corr(spy_r)

        # [T13] ช่วงราคาเฉลี่ย 14 วัน (ATR)
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        f["t13_atr_14_pct"] = tr.rolling(14).mean() / c
        # [T14] ราคาห่างจากเส้นค่าเฉลี่ยกี่ %
        for w in (20, 50, 200):
            f[f"t14_dist_ma{w}"] = c / c.rolling(w).mean() - 1
        # [T15] RSI: ราคาขึ้น-ลงมากไปไหม
        dlt = c.diff()
        up = dlt.clip(lower=0).ewm(alpha=1 / 14).mean()
        dn = (-dlt.clip(upper=0)).ewm(alpha=1 / 14).mean()
        rs = up / dn.replace(0, np.nan)
        f["t15_rsi_14"] = np.where((dn == 0) & (up > 0), 100.0, 100 - 100 / (1 + rs))
        # [T16] MACD histogram: แรง + ทิศทางแนวโน้ม
        macd = c.ewm(span=12).mean() - c.ewm(span=26).mean()
        f["t16_macd_hist"] = (macd - macd.ewm(span=9).mean()) / c
        # [T17] ราคาลงมาจากจุดสูงสุดในรอบปีเท่าไร
        f["t17_drawdown_252d"] = c / c.rolling(252, min_periods=252).max() - 1
        # [T18] รูปร่างการกระจายของ return 60 วัน
        f["t18_skew_60d"] = r.rolling(60).skew()
        f["t18_kurt_60d"] = r.rolling(60).kurt()

        # ---------- TARGET (ค่าในอนาคต: ห้ามใช้เป็น input) ----------
        f["y_vol_next5d"] = lr[::-1].rolling(5).std()[::-1].shift(-1) * np.sqrt(252)   # ความผันผวน 5 วันข้างหน้า
        hvar95 = -r.rolling(252, min_periods=252).quantile(0.05)
        f["y_var_breach_next"] = (r.shift(-1) < -hvar95).astype(float).where(hvar95.notna() & r.shift(-1).notna())
        f["y_next_ret"] = r.shift(-1)

        f = f.join(M)
        f.insert(0, "ticker", t)
        out.append(f)

    F = pd.concat(out).rename_axis("date").reset_index().sort_values(["date", "ticker"])
    feat_cols = [c for c in F.columns if c not in ("date", "ticker") and not c.startswith("y_")]
    F[feat_cols] = F[feat_cols].replace([np.inf, -np.inf], np.nan)
    F = F.dropna(subset=feat_cols)
    return F, feat_cols


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "folder", nargs="?", type=Path, default=DEFAULT_FOLDER,
        help="โฟลเดอร์ที่มีไฟล์ CSV ทั้ง 13 ไฟล์ (ค่าเริ่มต้น: โฟลเดอร์เดียวกับสคริปต์นี้)",
    )
    parser.add_argument(
        "--out", type=Path, default=None,
        help="พาธไฟล์ CSV ปลายทาง (ค่าเริ่มต้น: <folder>/ml_features_6stocks.csv)",
    )
    args = parser.parse_args(argv)
    folder = args.folder.resolve()
    out_path = args.out.resolve() if args.out is not None else folder / "ml_features_6stocks.csv"

    F, feat_cols = build_features(folder)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    F.to_csv(out_path, index=False, float_format="%.6f")

    print(f"บันทึก {out_path}: {len(F):,} แถว, {len(feat_cols)} features")
    print("ช่วงวันที่:", F.date.min().date(), "ถึง", F.date.max().date())
    print(F.groupby("ticker").size().to_string())


if __name__ == "__main__":
    main()
