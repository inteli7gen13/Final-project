"""ฟังก์ชันที่ใช้ร่วมกันในงาน ML regime (เขียนใหม่ในโฟลเดอร์นี้ ไม่ import จากโค้ดส่วนอื่นของโปรเจกต์)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # ให้ import config ได้
import config  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # พิมพ์ภาษาไทยบน Windows ได้


def ensure_dirs():
    for folder in (config.DATA_OUT, config.FIG_DIR, config.TABLE_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def find_investing_file(keyword: str) -> Path:
    """หาไฟล์ Investing.com จากคำในชื่อไฟล์ ต้องเจอพอดี 1 ไฟล์"""
    hits = [p for p in config.INVESTING_DIR.glob("*.csv") if keyword in p.name and "ml_features" not in p.name]
    if len(hits) != 1:
        raise FileNotFoundError(f"หาไฟล์ที่มีคำว่า '{keyword}' ไม่เจอหรือเจอมากกว่า 1 ไฟล์: {[h.name for h in hits]}")
    return hits[0]


def to_number(text) -> float:
    """แปลงตัวเลขแบบ Investing.com: '3,450.10' / '1.25M' / '-' -> float"""
    s = str(text).replace(",", "").strip()
    if s in ("", "nan", "-"):
        return np.nan
    multiplier = {"K": 1e3, "M": 1e6, "B": 1e9}
    return float(s[:-1]) * multiplier[s[-1]] if s[-1] in multiplier else float(s)


def load_investing_close(keyword: str) -> pd.Series:
    """ราคาปิดจากไฟล์ Investing.com เรียงจากเก่าไปใหม่

    คอลัมน์แรกคือวันที่แบบ MM/DD/YYYY คอลัมน์ที่สองคือราคาปิด (ไฟล์ต้นฉบับเรียงจากใหม่ไปเก่า)
    """
    raw = pd.read_csv(find_investing_file(keyword), encoding="utf-8-sig", dtype=str)
    dates = pd.to_datetime(raw.iloc[:, 0], format="%m/%d/%Y")
    close = raw.iloc[:, 1].map(to_number).to_numpy(dtype=float)
    series = pd.Series(close, index=pd.DatetimeIndex(dates, name="date"), name=keyword)
    return series[~series.index.duplicated()].sort_index()


def trading_sessions(start, end) -> pd.DatetimeIndex:
    """วันซื้อขายของตลาดหุ้นนิวยอร์ก (ใช้ตัดแถวขยะ เช่น วันหยุดที่หลุดมาในไฟล์ Investing)"""
    import exchange_calendars as xc
    sessions = pd.DatetimeIndex(xc.get_calendar("XNYS").sessions_in_range(start, end))
    return sessions.tz_localize(None) if sessions.tz is not None else sessions


def load_daily_returns() -> pd.DataFrame:
    """log return ทศนิยมของหุ้น 6 ตัว (คอลัมน์ <หุ้น>_Return) index เป็นวันที่"""
    data = pd.read_csv(config.DAILY_RETURNS, encoding="utf-8-sig")
    data["Date"] = pd.to_datetime(data["Date"], format="%Y-%m-%d")
    returns = data.set_index("Date")[[f"{s}_Return" for s in config.STOCKS]]
    returns.columns = config.STOCKS
    returns.index.name = "date"
    return returns.sort_index()


def split_of(index: pd.DatetimeIndex) -> pd.Series:
    """ป้าย train / test ตามวันที่ใน config (วันที่อยู่ระหว่างสองช่วงถือว่าไม่ใช้)"""
    label = np.where(index <= pd.Timestamp(config.TRAIN_END), "train",
                     np.where(index >= pd.Timestamp(config.TEST_START), "test", "gap"))
    return pd.Series(label, index=index, name="split")


def portfolio_log_returns(stock_log_returns: pd.DataFrame, weights: dict) -> pd.Series:
    """log return ของพอร์ตที่ปรับน้ำหนักทุกวัน: log -> simple -> ถ่วงน้ำหนัก -> log

    ห้ามเอา log return คูณน้ำหนักแล้วบวกตรง ๆ เพราะ log return บวกข้ามหุ้นไม่ได้
    """
    names = [s for s, w in weights.items() if w > 0]
    w = np.array([weights[s] for s in names], dtype=float)
    if not np.isclose(w.sum(), 1):
        raise ValueError(f"น้ำหนักรวมต้องเท่ากับ 1 แต่ได้ {w.sum():.4f}")
    simple = np.expm1(stock_log_returns[names].to_numpy()) @ w
    return pd.Series(np.log1p(simple), index=stock_log_returns.index)


def historical_var(returns, confidence: float) -> float:
    """Historical VaR (หน่วย log return, ค่าบวก = ขาดทุน) ใช้ quantile แบบ linear เหมือนส่วนอื่นของโปรเจกต์"""
    values = np.asarray(returns, dtype=float)
    values = values[np.isfinite(values)]
    return float(-np.quantile(values, 1 - confidence, method="linear"))


def portfolio_weights() -> dict:
    """พอร์ตที่ใช้ในขั้นที่ 2: Equal_6 และพอร์ต Sharpe อันดับ 1"""
    equal = {s: 1 / len(config.STOCKS) for s in config.STOCKS}
    if config.SHARPE_WEIGHTS_PCT:
        sharpe = {s: config.SHARPE_WEIGHTS_PCT.get(s, 0) / 100 for s in config.STOCKS}
        source = "กำหนดใน config.SHARPE_WEIGHTS_PCT"
    else:
        locked = pd.read_csv(config.LOCKED_PORTFOLIOS, encoding="utf-8-sig")
        row = locked[locked["Validation_Rank"] == config.SHARPE_RANK].iloc[0]
        sharpe = {s: float(row[s]) / 100 for s in config.STOCKS}
        source = f"{config.LOCKED_PORTFOLIOS.name} (Validation_Rank {config.SHARPE_RANK})"
    name = f"Sharpe_Rank{config.SHARPE_RANK}"
    return {"Equal_6": (equal, "หุ้นละ 1/6"), name: (sharpe, source)}
