# ข้อมูลสำหรับทำ ML — Risk Analysis Project

## ไฟล์
- `ml_features_6stocks.csv` — ไฟล์หลักสำหรับ train/test (ใช้ไฟล์นี้ไฟล์เดียวก็พอ)
- `features_v2.py` — สคริปต์สร้างไฟล์ข้างบน (ใช้เมื่อต้องการอัปเดตข้อมูลหรือแก้ feature)
  - รัน: `python features_v2.py <โฟลเดอร์ที่มีไฟล์ราคา 13 ไฟล์>`
- ไฟล์ราคา 13 ไฟล์จาก Investing.com (หุ้น 6 ตัว, SPY, US10Y, US2Y, VIX, DXY, WTI, Gold)

## โครงสร้าง ml_features_6stocks.csv
- 1 แถว = หุ้น 1 ตัว x 1 วัน — 7,554 แถว (6 หุ้น x 1,259 วัน), 30 พ.ย. 2021 – 4 ธ.ค. 2026
- `date`, `ticker` — ระบุแถว
- Feature 35 คอลัมน์ (ใช้เป็น input)
  - `p1_` … `p12_` = Price & Volume
  - `t13_` … `t18_` = Technical indicators
  - `m1_` … `m6_`, `spy_vol_20d` = Macro (ค่าเท่ากันทุกหุ้นในวันเดียวกัน)
- Target 3 คอลัมน์ (เฉลย — ห้ามใช้เป็น input)
  - `y_vol_next5d` — ความผันผวน 5 วันข้างหน้า (ต่อปี) → regression (งานหลัก)
  - `y_var_breach_next` — พรุ่งนี้ลงเกิน Historical VaR 95% หรือไม่ (0/1, เกิดประมาณ 6%) → classification
  - `y_next_ret` — return พรุ่งนี้ (ทายยากมาก ไม่แนะนำ)
- แถวท้ายสุดของแต่ละหุ้นมี target ว่าง (เพราะยังไม่มีอนาคต) → dropna ก่อน train

## กฎสำคัญ
1. **ห้ามใช้คอลัมน์ `y_` เป็น input**
2. **แบ่งตามเวลา ห้ามสุ่ม** (ห้าม `train_test_split(shuffle=True)`)
   - train: ถึง 2024-12-31 / validation: 2025 / test: 2026
3. **ต้องมี baseline**: ใช้ `p4_ewma_vol` เป็นคำตอบของ `y_vol_next5d` ตรง ๆ → โมเดลต้องชนะค่านี้
4. งาน regime ใช้ macro + `spy_vol_20d` แค่ 1 แถวต่อวัน (เช่น `df.drop_duplicates("date")`) เพราะค่าซ้ำกันทุกหุ้น
5. VaR breach มีคลาส 1 น้อย → ใช้ `class_weight="balanced"` และดู precision/recall ไม่ใช่ accuracy

## การทดลองที่แนะนำ (สำหรับสไลด์)
| ครั้ง | feature ที่ใช้ |
|---|---|
| 1 | `p*` (Price & Volume) |
| 2 | `p*` + `t*` (เพิ่ม Technical) |
| 3 | `p*` + `t*` + `m*` (เพิ่ม Macro) |

เทียบ RMSE/MAE บน test กับ baseline → บอกได้ว่ากลุ่ม feature ไหนช่วยจริง + กราฟ feature importance

## ตัวอย่างโค้ดเริ่มต้น
```python
import pandas as pd, numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

df = pd.read_csv("ml_features_6stocks.csv", parse_dates=["date"]).dropna(subset=["y_vol_next5d"])
X_cols = [c for c in df.columns if c not in ("date","ticker") and not c.startswith("y_")]

train = df[df.date <= "2024-12-31"]
test  = df[df.date >= "2026-01-01"]

model = RandomForestRegressor(n_estimators=300, min_samples_leaf=20, random_state=0, n_jobs=-1)
model.fit(train[X_cols], train["y_vol_next5d"])

print("Baseline MAE:", mean_absolute_error(test["y_vol_next5d"], test["p4_ewma_vol"]))
print("RF MAE      :", mean_absolute_error(test["y_vol_next5d"], model.predict(test[X_cols])))
print(pd.Series(model.feature_importances_, X_cols).sort_values(ascending=False).head(10))
```

## หมายเหตุข้อมูล
- ราคาจาก Investing.com ไม่ได้ปรับปันผล (ผลต่อความผันผวนรายวันน้อย)
- ไฟล์ทองขาดประมาณ 200 วันทำการ → เติมด้วยค่าล่าสุดที่รู้ (ไม่เกิน 5 วัน)
- Yield ใช้ผลต่าง (จุด) ไม่ใช่ % เปลี่ยน
