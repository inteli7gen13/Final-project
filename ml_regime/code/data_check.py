"""ขั้นที่ 0: ตรวจไฟล์ input ก่อนทำ ML regime

รัน:  python code/data_check.py   (จากโฟลเดอร์ ml_regime)
พิมพ์คอลัมน์ ช่วงวันที่ จำนวนแถว ค่าว่าง และปัญหารูปแบบข้อมูล แล้วบันทึก reports/tables/data_check.csv
ถ้าเจอปัญหาระดับ "หยุด" ให้แก้ก่อนรันขั้นที่ 1
"""
import pandas as pd

from common import (config, ensure_dirs, find_investing_file, load_daily_returns,
                    load_investing_close, trading_sessions)

issues = []  # (ไฟล์, ระดับ, รายละเอียด)


def note(source, level, text):
    issues.append({"file": source, "level": level, "detail": text})
    print(f"  [{level}] {text}")


def check_investing(keyword, label):
    path = find_investing_file(keyword)
    raw = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    print(f"\n=== {label} (Investing.com) ===")
    print(f"  ไฟล์: {path.name}")
    print(f"  คอลัมน์ ({raw.shape[1]}): {list(raw.columns)}")
    print(f"  แถว: {len(raw):,} | ค่าว่างต่อคอลัมน์: {raw.isna().sum().to_dict()}")
    first = raw.iloc[:, 0].astype(str)
    if first.str.fullmatch(r"\d{2}/\d{2}/\d{4}").all():
        note(label, "แจ้ง", "วันที่เป็นรูปแบบ MM/DD/YYYY (แปลงด้วย format='%m/%d/%Y' ห้ามให้ pandas เดา)")
    else:
        note(label, "หยุด", "มีวันที่ที่ไม่ใช่รูปแบบ MM/DD/YYYY")
    dates = pd.to_datetime(first, format="%m/%d/%Y", errors="coerce")
    if dates.is_monotonic_decreasing:
        note(label, "แจ้ง", "ข้อมูลเรียงจากใหม่ไปเก่า (โค้ดเรียงใหม่ให้เก่าไปใหม่แล้ว)")
    if dates.duplicated().any():
        note(label, "เตือน", f"วันที่ซ้ำ {int(dates.duplicated().sum())} แถว (เก็บแถวแรก)")
    numeric = raw.iloc[:, 1:5].astype(str)
    if numeric.apply(lambda c: c.str.contains(",")).any().any():
        note(label, "แจ้ง", "ตัวเลขมีจุลภาค เช่น 1,234.5 (to_number() ตัดจุลภาคให้)")
    pct = raw.iloc[:, -1].astype(str)
    if pct.str.endswith("%").any():
        note(label, "แจ้ง", "คอลัมน์สุดท้ายเป็น % เปลี่ยนแปลงแบบข้อความ (ไม่ใช้ คำนวณ log return เองจากราคาปิด)")
    close = load_investing_close(keyword)
    sessions = trading_sessions(close.index.min(), close.index.max())
    extra = close.index.difference(sessions)
    missing = sessions.difference(close.index)
    if len(extra):
        note(label, "เตือน", f"มี {len(extra)} แถวในวันที่ตลาดหุ้นสหรัฐฯ ปิด (ตัดทิ้ง): {[str(d.date()) for d in extra[:8]]}")
    if len(missing):
        note(label, "เตือน", f"ขาด {len(missing)} วันซื้อขาย: {[str(d.date()) for d in missing[:8]]}")
    if (close <= 0).any():
        note(label, "หยุด", "มีราคาปิด <= 0")
    print(f"  ช่วงวันที่: {close.index.min().date()} ถึง {close.index.max().date()} | ราคาปิด {close.min():.2f}–{close.max():.2f}")
    return close[close.index.isin(sessions)]


def main():
    ensure_dirs()
    spy = check_investing(config.SPY_KEYWORD, "SPY")
    note("SPY", "แจ้ง", "ราคา Investing.com ไม่รวมปันผล: SPY log return ต่ำกว่าจริงเล็กน้อยในวัน ex-dividend (ราว 0.3% ไตรมาสละครั้ง)")
    vix = check_investing(config.VIX_KEYWORD, "VIX")

    print("\n=== daily_returns.csv (yfinance Adj Close) ===")
    raw = pd.read_csv(config.DAILY_RETURNS, encoding="utf-8-sig")
    print(f"  ไฟล์: {config.DAILY_RETURNS}")
    print(f"  คอลัมน์ ({raw.shape[1]}): {list(raw.columns)}")
    returns = load_daily_returns()
    print(f"  แถว: {len(returns):,} | ช่วงวันที่: {returns.index.min().date()} ถึง {returns.index.max().date()}")
    print(f"  ค่าว่างต่อหุ้น: {returns.isna().sum().to_dict()}")
    if not raw["Date"].astype(str).str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        note("daily_returns", "หยุด", "วันที่ไม่ใช่รูปแบบ YYYY-MM-DD")
    if returns.isna().any().any():
        note("daily_returns", "เตือน", "มีผลตอบแทนว่าง วันนั้นจะไม่ถูกใช้ในพอร์ต")
    big = (returns.abs() > 0.25).sum().sum()
    if big:
        note("daily_returns", "เตือน", f"มี {big} ค่าที่ |log return| > 25% ตรวจว่าเป็นทศนิยม ไม่ใช่ %")

    if config.ML_FEATURES.exists():
        print("\n=== ml_features_6stocks.csv (ตรวจเฉย ๆ ไม่ได้ใช้ในขั้นที่ 1–2) ===")
        ml = pd.read_csv(config.ML_FEATURES, usecols=[0, 1])
        ml_dates = pd.to_datetime(ml.iloc[:, 0])
        print(f"  แถว: {len(ml):,} | หุ้น: {sorted(ml.iloc[:, 1].unique())} | ช่วงวันที่: {ml_dates.min().date()} ถึง {ml_dates.max().date()}")
        cols = pd.read_csv(config.ML_FEATURES, nrows=0).columns
        targets = [c for c in cols if c.startswith("y_")]
        note("ml_features", "แจ้ง", f"มีคอลัมน์ target {targets} ซึ่งงาน regime (unsupervised) ไม่ใช้")

    print("\n=== ความสอดคล้องระหว่างไฟล์ ===")
    common = returns.index.intersection(spy.index).intersection(vix.index)
    only_returns = returns.index.difference(common)
    print(f"  วันที่ตรงกันทั้ง 3 ไฟล์: {len(common):,} ({common.min().date()} ถึง {common.max().date()})")
    if len(only_returns):
        note("ทุกไฟล์", "แจ้ง", f"daily_returns มี {len(only_returns)} วันที่ไม่มี SPY/VIX: {[str(d.date()) for d in only_returns[:8]]} (ตัดออก)")
    history = spy.index[spy.index < returns.index.min()]
    if len(history) >= config.VOL_WINDOW:
        note("SPY", "แจ้ง", f"SPY มีข้อมูลก่อน daily_returns {len(history)} วัน จึงคำนวณ rolling {config.VOL_WINDOW} วันได้ตั้งแต่วันแรก")

    train_end, test_start = pd.Timestamp(config.TRAIN_END), pd.Timestamp(config.TEST_START)
    train = common[common <= train_end]
    test = common[common >= test_start]
    gap = common[(common > train_end) & (common < test_start)]
    print(f"  Train: {train.min().date()} ถึง {train.max().date()} ({len(train)} วัน)")
    print(f"  Test : {test.min().date()} ถึง {test.max().date()} ({len(test)} วัน)")
    if len(gap):
        note("config", "หยุด", f"มี {len(gap)} วันอยู่ระหว่าง TRAIN_END กับ TEST_START")
    if train.max() != train_end:
        note("config", "เตือน", f"TRAIN_END {train_end.date()} ไม่ใช่วันที่มีข้อมูล (วัน train สุดท้ายคือ {train.max().date()})")
    grid_split = returns.index[int(len(returns) * 0.7)]
    if grid_split != test_start:
        note("config", "แจ้ง", f"grid_search.py ใน repo แบ่ง 70/30 ให้ test เริ่ม {grid_split.date()} "
                               f"แต่ config ใช้ {test_start.date()} (ตาม prompt) ปรับได้ใน config.py")
    event = pd.Timestamp(config.STRESS_EVENT_START)
    note("config", "แจ้ง" if event >= test_start else "เตือน",
         f"STRESS_EVENT_START {event.date()} อยู่ในช่วง {'test' if event >= test_start else 'train'}")

    table = pd.DataFrame(issues)
    table.to_csv(config.TABLE_DIR / "data_check.csv", index=False, encoding="utf-8-sig")
    stop = table["level"].eq("หยุด").sum() if len(table) else 0
    print(f"\nสรุป: หยุด {stop} | เตือน {table['level'].eq('เตือน').sum()} | แจ้ง {table['level'].eq('แจ้ง').sum()}")
    print("บันทึก:", config.TABLE_DIR / "data_check.csv")
    if stop:
        raise SystemExit("มีปัญหาระดับ 'หยุด' แก้ก่อนรันขั้นที่ 1")


if __name__ == "__main__":
    main()
