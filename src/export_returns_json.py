"""Export daily log returns for the browser dashboard: returns_data.json and returnsData.ts."""

# ส่งออก log return รายวัน ln(P_t / P_{t-1}) ของหุ้นทั้ง 6 ตัว (ไฟล์เล็ก ~30 KB)
# ให้แดชบอร์ดคำนวณเองในเบราว์เซอร์ (portfolioEngine.ts แปลงเป็น simple ก่อนรวมพอร์ต)
#   returns_data.json  -> แนบเป็นไฟล์
#   returnsData.ts     -> ไฟล์ TypeScript พร้อมใช้ (ใช้คู่กับ portfolioEngine.ts)

import argparse
import json
from pathlib import Path

import numpy as np

from data_loader import CODE_DIR, DATA_DIR, REPORT_DIR, stocks
from historical_risk import load_daily_returns


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--returns", type=Path, default=DATA_DIR / "daily_returns.csv")
    args = parser.parse_args()

    try:
        returns = load_daily_returns(args.returns)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Cannot load returns: {error}\n")

    values = returns[stocks].to_numpy(dtype=float)
    payload = {
        "dates": [d.strftime("%Y-%m-%d") for d in returns.index],
        "stocks": list(stocks),
        # ค่าที่หายเป็น null
        "returns": [[None if not np.isfinite(v) else round(float(v), 8) for v in row] for row in values],
    }
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORT_DIR / "returns_data.json"
    ts_path = CODE_DIR / "returnsData.ts"
    json_path.write_text(text, encoding="utf-8")
    ts_path.write_text(
        'import type { ReturnsData } from "./portfolioEngine";\n\n'
        f"export const returnsData: ReturnsData = {text};\n",
        encoding="utf-8",
    )

    missing = int(np.isnan(values).sum())
    print(f"Days: {len(returns)} | stocks: {', '.join(stocks)}")
    print(f"Period: {payload['dates'][0]} to {payload['dates'][-1]} | missing values: {missing}")
    print("Saved:", json_path)
    print("Saved:", ts_path)
if __name__ == "__main__":
    main()
