# Risk Analysis: ผลตอบแทนรายวัน, VaR และ Backtest

วิเคราะห์ความเสี่ยงของหุ้น 6 ตัว ได้แก่ ASML, META, KO, CVX, WMB และ KHC
จากราคาปิดปรับปรุงย้อนหลัง 1 ปี ทั้งโปรเจกต์ใช้ **log return** `r = ln(P_t / P_{t-1})` ตั้งแต่ 2026-12-06

## สารบัญ

1. [ภาพรวม](#1-ภาพรวม)
2. [โครงสร้างโฟลเดอร์และไฟล์](#2-โครงสร้างโฟลเดอร์และไฟล์)
3. [ติดตั้งและรัน](#3-ติดตั้งและรัน)
4. [ข้อมูลราคาและผลตอบแทนรายวัน](#4-ข้อมูลราคาและผลตอบแทนรายวัน)
5. [Log return: สูตรและหน่วย](#5-log-return-สูตรและหน่วย)
6. [Historical VaR รายหุ้น](#6-historical-var-รายหุ้น)
7. [Grid ของน้ำหนัก](#7-grid-ของน้ำหนัก)
8. [Backtest พอร์ตและ VaR รายหุ้น](#8-backtest-พอร์ตและ-var-รายหุ้น)
9. [Grid Search แบบ Train / Validation / Final Test](#9-grid-search-แบบ-train--validation--final-test)
10. [Monte Carlo VaR](#10-monte-carlo-var)
11. [บันทึกการเปลี่ยนแปลง](#11-บันทึกการเปลี่ยนแปลง)
12. [ผลรันรอบก่อน (simple return)](#12-ผลรันรอบก่อน-simple-return)

## 1. ภาพรวม

แต่ละขั้นเป็นสคริปต์ใน `src/` อ่านผลตอบแทนจาก `data/daily_returns.csv` ยกเว้นขั้นแรกที่สร้างไฟล์นี้

| ขั้น | สคริปต์ | ทำอะไร | ผลลัพธ์หลัก |
| --- | --- | --- | --- |
| 1 | `data_loader.py` | ดึงราคาและคำนวณ log return รายวัน เก็บชุดหุ้น 4 จาก 6 ตัวทั้ง 15 ชุดไว้ใน `groups` | `data/daily_returns.csv`, `reports/daily_log_returns.png` |
| 2 | `historical_risk.py` | Historical VaR ระยะ 1 วันรายหุ้น 95% และ 99% | `data/historical_var.csv` |
| 3 | `parametric_var.py`, `var_methods.py` | Parametric VaR และเปรียบเทียบวิธี VaR | `data/parametric_var.csv`, `data/var_comparison.csv` |
| 4 | `grid_search.py` | เลือกชุดหุ้นและน้ำหนักจากข้อมูลฝึก | `data/grid_search_results.csv`, `data/grid_search_top.csv` |
| 5 | `backtest.py` | ทดสอบพอร์ตเทียบ Equal_6 และ backtest Historical/Parametric VaR รายหุ้น | `data/backtest_*.csv`, `reports/backtest_*.png`, `reports/backtest_run.json` |
| 6 | `sharpe_search.py` | คัดพอร์ตแบบ Train / Validation / Final Test (buy and hold) | `data/sharpe_*.csv`, `reports/sharpe_final_test.png`, `reports/sharpe_run.json` |
| 7 | `monte_carlo.py` | Monte Carlo VaR/CVaR หลายวัน (normal และ bootstrap) ของพอร์ตที่เลือก | `data/monte_carlo_var.csv`, `data/monte_carlo_compare.csv`, `reports/monte_carlo_*.png`, `reports/monte_carlo_run.json` |
| 8 | `export_dashboard_data.py`, `export_returns_json.py` | ส่งออกข้อมูลให้ Dashboard (`portfolioEngine.ts`) | `reports/dashboard_data.json`, `reports/returns_data.json`, `src/returnsData.ts` |

ตัวเลขผลรันแบบ log return ล่าสุดเทียบกับรอบก่อนอยู่ในหัวข้อ 11 (รายการ 2026-12-06)
ส่วนตัวเลขในหัวข้อ 12 เป็นผลของรอบก่อนที่ใช้ simple return คงไว้ตามวันที่บันทึก

## 2. โครงสร้างโฟลเดอร์และไฟล์

```text
data_analysis/
├── src/                  โค้ด Python, TypeScript และ test_*.py
├── data/                 ไฟล์ CSV ทั้งข้อมูลเข้าและผลลัพธ์
├── reports/              กราฟ PNG และรายงาน JSON
├── README.md
└── requirements.txt
```

ตัวอย่างไฟล์หลัก: `src/backtest.py`, `data/backtest_portfolio_summary.csv`
และ `reports/backtest_portfolio.png`
เปิดโฟลเดอร์ `data_analysis` ใน VS Code แล้วขยาย `src`, `data` หรือ `reports` ใน Explorer
คำสั่งด้านล่างรันจากโฟลเดอร์หลักนี้ สคริปต์หาตำแหน่งข้อมูลเริ่มต้นจากที่ตั้งไฟล์โค้ด
จึงกด Run Python File ใน VS Code ได้แม้ working directory ต่างกัน
หากระบุ `--prices`, `--returns` หรือพาธผลลัพธ์เอง ให้ระบุพาธจาก working directory ที่ใช้อยู่

### ไฟล์ในโปรเจกต์

- `src/data_loader.py` ดึงราคา ตรวจข้อมูล คำนวณ log return สร้าง CSV และกราฟ
  พร้อมฟังก์ชัน `log_to_simple`, `simple_to_log`, `portfolio_log_returns`, `growth_from_log`
- `src/convert_to_log_returns.py` แปลง `daily_returns.csv` แบบ simple เดิมเป็น log ครั้งเดียว
- `data/daily_returns_simple.csv` สำเนา simple return เดิม (สร้างตอนแปลง) ไว้เทียบผล
- `requirements.txt` ระบุเวอร์ชันไลบรารีสำหรับติดตั้ง environment ของโปรเจกต์
- `src/test_data_loader.py` ทดสอบการตรวจข้อมูล การคำนวณ และการเลือกช่วงวันซื้อขาย
- `data/sample_prices.csv` ราคาตัวอย่าง 5 วันสำหรับตรวจสูตรและกรณีราคาหาย
- `data/daily_returns.csv` ตารางผลตอบแทนสองหน่วยสำหรับหุ้นทั้ง 6 ตัว
- `reports/daily_log_returns.png` กราฟ log return รายวันแบบ 3 แถว × 2 คอลัมน์
  (ก่อน 2026-12-06 ชื่อ `daily_returns.png` และเป็น simple return)
- `src/historical_risk.py` คำนวณ Historical VaR รายหุ้นจาก log return ทศนิยม
- `src/test_historical_risk.py` ทดสอบควอนไทล์ หน่วยตัวเลข เครื่องหมาย และข้อมูลที่ขาดหรือผิดรูปแบบ
- `data/historical_var.csv` ผล Historical VaR รายหุ้นพร้อมจำนวนข้อมูลและช่วงวันที่ที่ใช้
- `src/parametric_var.py`, `src/var_methods.py` คำนวณ Parametric VaR และเปรียบเทียบวิธี VaR
  สร้าง `data/parametric_var.csv` และ `data/var_comparison.csv`
- `src/test_parametric_var.py` ทดสอบ Parametric VaR, `var_by_method`, ความสอดคล้องของ grid search แบบเวกเตอร์
  และค่าจริงใน `RealDataRegression`
- `src/grid_search.py` เลือกชุดหุ้นและน้ำหนักจากข้อมูลฝึก โดยยังคงหุ้น 4 จาก 6 ตัวทั้ง 15 ชุด
  สร้าง `data/grid_search_results.csv` และ `data/grid_search_top.csv`
- `src/test_grid_search.py` ทดสอบ `remainder_weight_grid`
- `src/sharpe_search.py`, `src/test_sharpe_search.py` วิธี Train/Validation/Final Test แบบ buy and hold
  สร้าง `data/sharpe_*.csv`, `reports/sharpe_final_test.png`, `reports/sharpe_run.json`
- `src/export_dashboard_data.py` สร้าง `reports/dashboard_data.json`
- `src/export_returns_json.py` สร้าง `reports/returns_data.json` และเขียนทับ `src/returnsData.ts`
- `src/portfolioEngine.ts`, `src/returnsData.ts` โค้ดและข้อมูลสำหรับ Dashboard
- `src/monte_carlo.py`, `src/test_monte_carlo.py` Monte Carlo VaR/CVaR (หัวข้อ 10)
  สร้าง `data/monte_carlo_var.csv`, `data/monte_carlo_compare.csv`, `reports/monte_carlo_paths.png`,
  `reports/monte_carlo_distribution.png`, `reports/monte_carlo_run.json`
- `src/backtest.py` ทดสอบพอร์ตและ VaR รายหุ้นบนข้อมูลที่ยังไม่ใช้เลือกพอร์ต
- `src/test_backtest.py` ทดสอบเวลาในการพยากรณ์ การเลือกพอร์ต ข้อมูลหาย และไฟล์ผลลัพธ์

## 3. ติดตั้งและรัน

คำสั่งทั้งหมดรันใน PowerShell จากโฟลเดอร์ `data_analysis`

### ติดตั้ง environment

ไลบรารีที่ใช้คือ pandas, numpy, yfinance, matplotlib และ exchange_calendars
เมื่อนำโปรเจกต์ไปใช้ในเครื่องใหม่ ให้สร้าง virtual environment และติดตั้งเวอร์ชันที่ใช้ทดสอบ

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

โฟลเดอร์นี้มี `.venv` แล้ว (Python 3.13 ติดตั้งตาม `requirements.txt`)
ใช้คำสั่งข้างบนเมื่อนำโปรเจกต์ไปใช้ในเครื่องใหม่

### รันทุกสคริปต์ตามลำดับ

ใช้ `data/daily_returns.csv` ที่มีอยู่ ไม่ดาวน์โหลดราคาใหม่

```powershell
.\.venv\Scripts\python.exe src/historical_risk.py
.\.venv\Scripts\python.exe src/parametric_var.py
.\.venv\Scripts\python.exe src/var_methods.py
.\.venv\Scripts\python.exe src/grid_search.py
.\.venv\Scripts\python.exe src/backtest.py
.\.venv\Scripts\python.exe src/export_dashboard_data.py
.\.venv\Scripts\python.exe src/export_returns_json.py
.\.venv\Scripts\python.exe src/sharpe_search.py
.\.venv\Scripts\python.exe src/monte_carlo.py      # ต้องรันหลัง grid_search.py และ sharpe_search.py
```

`src/convert_to_log_returns.py` แปลงข้อมูลเป็น log return ไปแล้วเมื่อ 2026-12-06 **ไม่ต้องรันอีก**
สคริปต์จะหยุดเองถ้ามี `data/daily_returns_simple.csv` อยู่แล้ว (ดูหัวข้อ 5)
ตัวเลือกของแต่ละสคริปต์อยู่ในหัวข้อของสคริปต์นั้น

### ดึงราคาใหม่

```powershell
.\.venv\Scripts\python.exe src/data_loader.py
```

คำสั่งนี้เขียนทับ `data/daily_returns.csv` ด้วยราคาล่าสุด ตัวเลขทุกขั้นถัดไปจึงจะต่างจากที่บันทึกไว้
รายละเอียดอยู่ในหัวข้อ 4

### รันการทดสอบ

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s src -v
```

ผลล่าสุด (2026-12-07): ผ่านทั้ง 130 ข้อ (2026-12-06: 104 ข้อ)

## 4. ข้อมูลราคาและผลตอบแทนรายวัน

สคริปต์ `src/data_loader.py`

### แหล่งราคาและช่วงวันที่

- ใช้ Yahoo Finance ผ่าน yfinance ด้วย `auto_adjust=False` และเลือก `Adj Close`
- ใช้ปฏิทิน `XNYS` ของ exchange_calendars สำหรับวันซื้อขายของหุ้นสหรัฐฯ ทั้ง 6 ตัว
  เลือกเฉพาะวันที่ตลาดปิดแล้ว และสิ้นสุดที่วันล่าสุดซึ่งราคาครบทั้ง 6 ตัว
- ช่วงผลตอบแทนเริ่มตั้งแต่วันซื้อขายแรกที่ตรงกับหรือถัดจากวันที่สิ้นสุดลบ 1 ปีปฏิทิน
  รวมวันสิ้นสุดด้วย ดึงแถวราคาของวันซื้อขายก่อนเริ่มช่วงเพิ่มอีกหนึ่งวัน
  แล้วตัดแถวราคาฐานนี้ออกหลังคำนวณ เพื่อให้ผลตอบแทนแถวแรกคำนวณได้
- เพิ่มแถวว่างให้วันซื้อขายที่หายจากข้อมูลทั้งหมดก่อนคำนวณ
  รายงานชื่อหุ้นและวันที่ของราคาที่ขาด รวมวันราคาฐานและวันท้ายที่ถูกตัดออกเพราะราคาไม่ครบ
- สร้าง `data/daily_returns.csv` และ `reports/daily_log_returns.png`
  CSV มี `Date` และคู่คอลัมน์ `<หุ้น>_Return`, `<หุ้น>_Return_Pct` รวม 13 คอลัมน์
  เก็บ log return เช่น ราคา 100 → 102 ได้ 0.019803 และ 1.980263 (ln 1.02) ไม่ใช่ 0.02
  สคริปต์เขียนทศนิยม 12 ตำแหน่งและวันที่ `YYYY-MM-DD` และใช้ช่องว่างสำหรับผลตอบแทนที่คำนวณไม่ได้
  ไฟล์ `data/daily_returns.csv` ปัจจุบันเขียนโดย `convert_to_log_returns.py` จึงเป็นรูปแบบนี้
  ส่วนสำเนา simple return เดิม `data/daily_returns_simple.csv` เคยบันทึกผ่าน Excel
  จึงเป็นวันที่ `D/M/YYYY` (เช่น `10/11/2025`) และทศนิยม 9 ตำแหน่ง ตัวอ่าน `load_daily_returns()` รับได้ทั้งสองแบบ
- กราฟมี 6 กราฟย่อย หุ้นละกราฟ แกน X เป็นวันที่ แกน Y เป็นเปอร์เซ็นต์
  และมีเส้นอ้างอิง 0% บันทึกภาพขนาด 2400 × 1600 พิกเซล
- เมื่อดึงข้อมูลล้มเหลว โปรแกรมแสดงสาเหตุและจบด้วยสถานะผิดพลาด

แหล่งข้อมูลคือ [Yahoo Finance](https://finance.yahoo.com/)
ดึงผ่าน [yfinance.download](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html)
และตรวจวันซื้อขายด้วย [exchange_calendars](https://github.com/gerrymanoim/exchange_calendars)

### ข้อมูลเข้า

- CSV มีคอลัมน์ `Date,ASML,META,KO,CVX,WMB,KHC` เช่น `sample_prices.csv`
  แต่ละแถวเป็นวันซื้อขายร่วมกันของหุ้นทั้ง 6 ตัว เรียงจากเก่าไปใหม่
  ราคาควรเป็นราคาปิดปรับปรุงถ้ามี มิฉะนั้นใช้ราคาปิด
- เรียกฟังก์ชันด้วย DataFrame ที่มี Date index ได้ด้วย
- รองรับ MultiIndex จาก yfinance ที่โหลดไว้แล้ว โดยเลือก `Adj Close` ก่อน `Close`
  และรองรับทั้งลำดับ (field, ticker) และ (ticker, field)
  `Close` ของข้อมูลเดิมที่ใช้ `auto_adjust=True` เป็นราคาปรับปรุงแล้ว
- ต้องมีคอลัมน์หุ้นครบทั้ง 6 ตัว วันที่ถูกต้อง ไม่ซ้ำ และเรียงขึ้น
  ราคาที่มีค่าต้องเป็นตัวเลขบวกที่มีค่าจำกัด มิฉะนั้นแจ้งข้อผิดพลาด
- ช่องราคาว่างเก็บเป็น NaN และรายงานวัน/หุ้นที่ขาด ไม่เติมหรือตัดแถวออก
  วันซื้อขายที่ราคาหายทั้งแถวต้องคงแถวนั้นไว้ด้วย
  สำหรับโหมด CSV ในเครื่อง ระบบอนุมานวันซื้อขายที่หายไปทั้งแถวจากช่องว่างระหว่างวันที่ไม่ได้
  เพราะช่องว่างอาจเป็นวันหยุดตลาด

### การคำนวณและคอลัมน์ใน CSV

`calculate_daily_returns(data)` คืน DataFrame ที่มี Date index และหุ้น 6 คอลัมน์
ตามลำดับข้างต้น ด้วยสูตร log return `ln(prices / prices.shift(1))`
ค่าเป็นทศนิยม เช่น ln(1.02) = 0.019803 คือราคาขึ้น 2% แถวแรกของราคาที่ส่งให้ฟังก์ชันจะได้ NaN
เพราะไม่มีราคาก่อนหน้า สำหรับโหมดดึงราคาจริง โปรแกรมรวมราคาฐานจากวันซื้อขายก่อนเริ่มช่วง
จึงคำนวณผลตอบแทนวันแรกของช่วงได้เมื่อราคาที่เกี่ยวข้องครบ
ถ้าราคาวันใดหาย ผลตอบแทนวันนั้นและวันซื้อขายถัดไปจะเป็น NaN
ไม่มีการคำนวณข้ามแถวที่ราคาหาย ส่วนวันหยุดใช้แถววันซื้อขายก่อนหน้าได้ตามปกติ

ใช้ `validate_prices(data)` เพื่อตรวจราคา และ `find_missing_prices(prices)`
กับราคาที่ตรวจแล้วเพื่อรับตารางคอลัมน์ Date/Stock ที่ระบุราคาหายทุกจุด

`build_export_table(daily_returns)` เพิ่มคอลัมน์สำหรับ CSV ตามลำดับหุ้นเดิม
คอลัมน์ `Date` ใช้รูปแบบ `YYYY-MM-DD` และแต่ละหุ้นมีสองคอลัมน์ดังนี้

| หุ้น | log return ทศนิยม | log return × 100 (ตัวเลข) |
| --- | --- | --- |
| ASML | `ASML_Return` | `ASML_Return_Pct` |
| META | `META_Return` | `META_Return_Pct` |
| KO | `KO_Return` | `KO_Return_Pct` |
| CVX | `CVX_Return` | `CVX_Return_Pct` |
| WMB | `WMB_Return` | `WMB_Return_Pct` |
| KHC | `KHC_Return` | `KHC_Return_Pct` |

`_Return_Pct = _Return × 100` เช่น 0.019803 และ 1.980263 แทน log return ของราคาที่ขึ้น 2%
แปลงกลับเป็น simple return ด้วย `e^r - 1` (Excel: `=EXP(x)-1`)
CSV เข้ารหัส UTF-8 พร้อม BOM และไม่มีเครื่องหมาย `%` ในช่องตัวเลข
เมื่อเปิดใน Excel ใช้รูปแบบ Number กับคอลัมน์ `_Return_Pct`
หรือใช้รูปแบบ Percentage กับคอลัมน์ `_Return` เพื่อแสดงเปอร์เซ็นต์

### รันและทดสอบ `data_loader.py`

รันเพื่อดึงราคาจริงและสร้างไฟล์ผลลัพธ์ด้วยคำสั่งนี้

```powershell
.\.venv\Scripts\python.exe src/data_loader.py
```

ใช้ข้อมูลตัวอย่างในเครื่องหรือตรวจการทดสอบด้วยคำสั่งต่อไปนี้

```powershell
.\.venv\Scripts\python.exe src/data_loader.py --prices data/sample_prices.csv
.\.venv\Scripts\python.exe -m unittest discover -s src -v
```

ทั้งโหมดราคาจริงและโหมด `--prices` เขียนทับ `data/daily_returns.csv`
กับ `reports/daily_log_returns.png` ทุกครั้งที่รันสำเร็จ

การรันแสดงแหล่งข้อมูล ช่วงวันที่ จำนวนวันซื้อขาย รายงานราคาหาย
ตัวอย่าง CSV 5 แถว และตำแหน่ง CSV/กราฟ พร้อมจำนวนชุดหุ้นเดิม
นำเข้าฟังก์ชันได้โดยไม่มีการดาวน์โหลดหรือพิมพ์ผลอัตโนมัติ
เมื่อใช้ `--prices data/sample_prices.csv` ตัวอย่าง ASML: 100 → 102 ให้ ln(1.02) = 0.019803,
วันที่ 2026-11-04 ราคาหาย จึงได้ NaN ทั้งวันที่ 4 และ 5 และวันที่ 6 (104.04 → 106.1208)
ได้ ln(1.02) = 0.019803 อีกครั้ง

การทดสอบครอบคลุมสูตร log return/วันแรก การบวก log return ข้ามเวลา วันหยุด ราคาหายและผลกระทบต่อวันถัดไป
ฟังก์ชันแปลงหน่วยและรวมพอร์ต (`portfolio_log_returns`, `growth_from_log`)
หุ้นไม่ครบ ราคาผิดรูปแบบ วันที่ผิด/ซ้ำ/ย้อนลำดับ การเลือกราคาปรับปรุง
และการคงชุดหุ้นเดิมทั้ง 15 ชุด
รวมการส่งออกตัวเลขทั้งสองหน่วย การดึงราคาฐานก่อนเริ่มช่วงหนึ่งปี
การเพิ่มแถวของวันซื้อขายที่หายทั้งวัน และการเลือกวันสิ้นสุดที่ราคาครบ

## 5. Log return: สูตรและหน่วย

ทั้งโปรเจกต์ใช้ **log return** แทน simple return แล้ว

```text
เดิม   R = P_t / P_{t-1} - 1
ใหม่   r = ln(P_t / P_{t-1}) = ln(1 + R)          R = e^r - 1
```

- `calculate_daily_returns()` คืน log return; คอลัมน์ `<หุ้น>_Return` และ `<หุ้น>_Return_Pct`
  ใน `daily_returns.csv` ใช้ชื่อเดิม แต่เก็บ log return (และ log return × 100)
- ฟังก์ชันช่วยใน `data_loader.py`: `log_to_simple` (expm1), `simple_to_log` (log1p),
  `portfolio_log_returns(log_returns, weights)` รับน้ำหนักทั้งแบบเวกเตอร์และเมทริกซ์ (หลายชุด)
  และ `growth_from_log` = `exp(cumsum(r))`
- **การทบต้น** เปลี่ยนจาก `cumprod(1 + R)` เป็น `exp(cumsum(r))` ทุกที่ (equity, drawdown, value_index)
  ผลตอบแทนรวม = `expm1(sum(r))` ยังรายงานเป็นเปอร์เซ็นต์ปกติ (simple) เพื่ออ่านเป็นกำไร/ขาดทุนจริง
- ผลตอบแทนต่อปี = `mean(r) × 252`, ความผันผวน = `std(r) × √252`, Sharpe คำนวณจาก log return
- ตัวอ่านไม่ตรวจ "return ต้อง ≥ -1" อีกแล้ว เหลือแค่ตรวจว่าเป็นตัวเลขจำกัด
  เพราะ log return ไม่มีขอบล่าง (เช่น -1.5 = ราคาเหลือ e^-1.5 ≈ 22% ของเดิม)

### ทำไมรวมพอร์ตต้องแปลงก่อน

log return **บวกข้ามเวลาได้** (ผลรวม log return รายวัน = log return ทั้งช่วง)
แต่ **ถ่วงน้ำหนักข้ามหุ้นไม่ได้** เพราะมูลค่าพอร์ตเป็นผลรวมของมูลค่าหุ้น ไม่ใช่ผลคูณ
จึงต้องแปลงเป็น simple → ถ่วงน้ำหนัก → แปลงกลับ

```text
r_portfolio = ln(1 + Σ w_i (e^{r_i} - 1))
```

ตัวอย่าง: พอร์ต 50/50 ที่หุ้นหนึ่ง +10% อีกหุ้น -10% ต้องได้ 0
ถ้าเอา log return คูณน้ำหนักตรง ๆ จะได้ 0.5 × (ln 1.1 + ln 0.9) = -0.50% ซึ่งผิด

- `grid_search.py`, `export_dashboard_data.py`, `backtest.py` (ปรับน้ำหนักทุกวัน) ใช้สูตรนี้
  `backtest.portfolio_returns` ยังใช้ `min_count`: ถ้าหุ้นที่มีน้ำหนักขาดข้อมูล วันนั้นเป็น NaN
- `sharpe_search.py` (buy and hold): มูลค่าหุ้น = `exp(cumsum(r))`, มูลค่าพอร์ต = ผลรวมมูลค่าถ่วงน้ำหนัก,
  log return รายวันของพอร์ต = `ln(wealth_t / wealth_{t-1})`
- `portfolioEngine.ts` (dashboard): `Math.expm1` ถ่วงน้ำหนักแล้ว `Math.log1p` กลับ, ทบต้นด้วย `Math.exp(r)`

### หน่วยของ VaR

`historical_var` และ `parametric_var` คำนวณบน log return โดยตรง VaR จึงอยู่ใน **หน่วย log return**
CVaR และการนับวันที่ขาดทุนเกิน VaR (`r < -VaR`) ก็ใช้หน่วย log เหมือนกัน
แปลงเป็นเงินที่เสียจริงด้วย

```text
สัดส่วนเงินที่เสีย = 1 - e^(-VaR)        เงินที่เสีย = (1 - e^(-VaR)) × เงินลงทุน
```

เช่น VaR = 4.85% (log) → เสียเงิน 1 - e^-0.0485 = 4.73% ของเงินลงทุน
ในแดชบอร์ด `varAmount`, `historicalVarAmount`, `parametricVarAmount` = `-Math.expm1(-VaR) × amount`

### ข้อมูลและวิธีรันใหม่

แปลง `data/daily_returns.csv` เดิมด้วย `ln(1 + R)` (ไม่ดาวน์โหลดราคาใหม่ เพื่อเทียบกับรอบก่อนได้)
แล้วรันทุกสคริปต์ใหม่ด้วยคำสั่งในหัวข้อ 3

`convert_to_log_returns.py` อ่านไฟล์ด้วย `load_daily_returns()` (รับวันที่ `D/M/YYYY` ที่ Excel บันทึก)
เขียน CSV ใหม่ในรูปแบบ `YYYY-MM-DD` ทศนิยม 12 ตำแหน่ง และสร้างกราฟ `reports/daily_log_returns.png` ใหม่
หากพบ `daily_returns_simple.csv` อยู่แล้วจะไม่แปลงซ้ำ (กันการ take log สองครั้ง)

### อ่านผลหลังเปลี่ยน

ตัวเลขเทียบก่อน/หลังอยู่ในหัวข้อ 11 "บันทึกการเปลี่ยนแปลง" (รายการ 2026-12-06)
Historical VaR หน่วย log สูงกว่าเดิมเล็กน้อยเพราะ `ln(1 + R) < R` เสมอ วันขาดทุนจึงติดลบมากขึ้น
แต่เมื่อแปลงกลับเป็นเงิน `1 - e^(-VaR)` จะได้ใกล้เคียงค่าเดิมมาก เพราะ log ไม่เปลี่ยนลำดับข้อมูล
(ต่างกันเฉพาะจากการ interpolate ระหว่างสองวัน) เช่น ASML 95%: 1 - e^-0.048497 = 4.734%
ผลตอบแทนต่อปี (`mean × 252`) ลดลงชัดเจนกว่า เพราะค่าเฉลี่ย log return ≈ ค่าเฉลี่ย simple − σ²/2
ส่วนความผันผวนแทบไม่เปลี่ยน Sharpe ของหุ้นผันผวนสูงจึงลดลงมากกว่า
และอาจทำให้ grid search เลือกพอร์ตต่างจากเดิม

ตัวเลขผลรันที่บันทึกพร้อมวันที่ในหัวข้อ 12 เป็น **ผลของรอบนั้น (simple return)**
คงไว้ตามเดิมเพื่อเทียบ

## 6. Historical VaR รายหุ้น

อ่านคอลัมน์ `<หุ้น>_Return` จาก `daily_returns.csv` แล้วประมาณระดับขาดทุนสำหรับ
1 วันซื้อขายด้วยผลตอบแทนในอดีตที่มีอยู่ทั้งหมด ให้น้ำหนักแต่ละวันเท่ากัน
สูตรสำหรับระดับความเชื่อมั่น c คือ

```text
Return_Quantile = quantile(log return ทศนิยม, 1 - c)
VaR = -Return_Quantile                 (หน่วย log return)
VaR_Pct = VaR × 100
เงินที่เสีย = 1 - e^(-VaR)
```

ใช้ `numpy.quantile(..., method="linear")` เพื่อประมาณค่าระหว่างข้อมูลที่อยู่ติดกัน
สำหรับความเชื่อมั่น 95% ใช้ควอนไทล์ 5% และสำหรับ 99% ใช้ควอนไทล์ 1%
วิธีนี้ตรงกับ `PERCENTILE.INC` ของ Excel เช่น `-PERCENTILE.INC(ช่วงผลตอบแทน, 0.05)`
สำหรับ VaR 95% ตัวอย่างผลตอบแทน `[-0.10, -0.05, 0, 0.05, 0.10]`
ได้ VaR 95% เท่ากับ 0.09 หรือ 9% และ VaR 99% เท่ากับ 0.098 หรือ 9.8%

VaR ที่เป็นบวกแสดงระดับขาดทุน เช่น `VaR = 0.04` หรือ `VaR_Pct = 4.00`
หมายถึง log return -4% ต่อวัน หรือเสียเงิน 1 - e^-0.04 = 3.92% ตามควอนไทล์ที่เลือก ภายใต้สมมติฐานว่าผลตอบแทนในอดีต
ใช้เป็นตัวแทนการกระจายของผลตอบแทนในช่วงถัดไปได้ การขาดทุนจริงอาจมากกว่าระดับ VaR
ถ้าควอนไทล์ของผลตอบแทนยังเป็นกำไร ค่า VaR จะติดลบตามสูตร โดยคงเครื่องหมายไว้
ข้อมูลเพียง 252 วันทำให้ค่าที่ความเชื่อมั่น 99% พึ่งพาข้อมูลหางล่างเพียงประมาณ 2–3 วัน

ตรวจหุ้นครบทั้ง 6 ตัว วันที่ถูกต้อง ไม่ซ้ำ และเรียงจากเก่าไปใหม่
ปฏิเสธผลตอบแทนที่ไม่ใช่ตัวเลขหรือมีค่าอนันต์ ค่าต่ำกว่า -1 รับได้เพราะ log return ไม่มีขอบล่าง
กรณีผลตอบแทนเป็นค่าว่าง จะรายงานวันและหุ้น แล้วตัดเฉพาะค่านั้นออกจากตัวอย่างของหุ้นนั้น
พร้อมบันทึก `Observations` และ `Dropped_Rows` ในผลลัพธ์
ถ้าหุ้นใดไม่มีผลตอบแทนที่ใช้ได้เลย โปรแกรมจะแสดงข้อผิดพลาด

รันการคำนวณจากไฟล์ผลตอบแทนที่เตรียมไว้ด้วยคำสั่งนี้

```powershell
.\.venv\Scripts\python.exe src/historical_risk.py
```

เปลี่ยนไฟล์ผลตอบแทนหรือระดับความเชื่อมั่นได้ เช่น

```powershell
.\.venv\Scripts\python.exe src/historical_risk.py --returns data/daily_returns.csv --confidence 0.95 0.99
.\.venv\Scripts\python.exe -m unittest discover -s src -v
```

สร้าง `data/historical_var.csv` มีหุ้นละหนึ่งแถว รวม 6 แถว
วาง VaR 95% และ 99% ไว้ข้างกันเพื่อเปรียบเทียบง่าย
ผลตอบแทนในไฟล์นี้ใช้หน่วยเปอร์เซ็นต์แบบตัวเลขและเก็บทศนิยม 4 ตำแหน่ง
เช่น `4.8497` หมายถึง log return -4.8497% (เสียเงิน 4.73%) ต่อ 1 วันซื้อขาย
เมื่อเปิดใน Excel ใช้รูปแบบ Number กับคอลัมน์ VaR
ผลลัพธ์มีคอลัมน์ดังนี้

| คอลัมน์ | ความหมาย |
| --- | --- |
| `Stock` | ชื่อหุ้น |
| `VaR_95_Pct` | Historical VaR ระยะ 1 วัน ที่ความเชื่อมั่น 95% ในหน่วยเปอร์เซ็นต์ |
| `VaR_99_Pct` | Historical VaR ระยะ 1 วัน ที่ความเชื่อมั่น 99% ในหน่วยเปอร์เซ็นต์ |
| `Observations`, `Dropped_Rows` | จำนวนผลตอบแทนที่ใช้ได้และจำนวนที่ขาด |
| `Start_Date`, `End_Date` | วันแรกและวันสุดท้ายของข้อมูลที่ใช้ได้ของหุ้นนั้น |

เมื่อระบุ `--confidence` เป็นระดับอื่น ชื่อคอลัมน์จะเปลี่ยนตามระดับนั้น
เช่น `--confidence 0.975` ได้คอลัมน์ `VaR_97.5_Pct`
ฟังก์ชัน `summarize_historical_var` คืนรายละเอียดเต็มและค่าทศนิยมสำหรับนำไปคำนวณต่อ
ส่วน `build_readable_summary` จัดผลลัพธ์เป็นตารางหุ้นละหนึ่งแถวสำหรับ CSV และหน้าจอ

แหล่งอ้างอิงวิธี Historical Simulation และควอนไทล์
[MathWorks](https://www.mathworks.com/help/risk/value-at-risk-estimation-and-backtesting.html)
และ [NumPy](https://numpy.org/doc/stable/reference/generated/numpy.quantile.html)

## 7. Grid ของน้ำหนัก

แก้ Grid ใน `src/grid_search.py` และ `src/export_dashboard_data.py` ให้ใช้
`remainder_weight_grid()` ร่วมกัน โดยเพิ่มน้ำหนักจากค่าต่ำสุดตามขั้นที่กำหนดกับหุ้นสามตัว
แล้วให้อีกตัวรับส่วนที่เหลือจนครบ 100% ผลัดตัวรับทั้งสี่ตำแหน่งและตัดชุดซ้ำ
ใช้หน่วยจำนวนเต็มจากค่าที่ป้อนเพื่อไม่ปัดขั้น 3% เป็น 1/33 หรือ 3.0303%
ตัวอย่าง `--step 0.03 --min-weight 0.05 --max-weight 0.35` ใน `grid_search.py`
ได้ 2,040 แบบต่อชุดหุ้น ทุกน้ำหนักอยู่ในช่วง 5–35% เช่น 20%, 23%, 26%, 31%
โดย 31% เป็นส่วนที่เหลือ ส่วนค่าปกติขั้น 10% ช่วง 10–40% ยังได้ 44 แบบเดิม
การแก้นี้เปลี่ยนวิธีสร้างน้ำหนักในสองสคริปต์ดังกล่าว ส่วนวิธีแบ่งข้อมูลและคิดคะแนน
ยังเป็นวิธีของแต่ละสคริปต์ตามคำอธิบายด้านล่าง

## 8. Backtest พอร์ตและ VaR รายหุ้น

แก้การ import ในสคริปต์ Parametric VaR, Grid Search, ตัวส่งออก Dashboard และชุดทดสอบ
ให้เรียก `historical_risk.py` ซึ่งเป็นชื่อไฟล์จริง ส่วน `historical_var.csv` ยังเป็นไฟล์ผลลัพธ์เดิม

รันทั้งสองแบบจาก `daily_returns.csv` ที่มีอยู่ โดยไม่มีการดาวน์โหลดใหม่:

```powershell
.\.venv\Scripts\python.exe src/backtest.py
.\.venv\Scripts\python.exe -m unittest discover -s src -v
```

ปรับการตั้งค่าได้ เช่น ช่วงย้อนหลังสำหรับ VaR และตำแหน่งบันทึกผล:

```powershell
.\.venv\Scripts\python.exe src/backtest.py --lookback 126 --train-ratio 0.7 --out-dir results
```

### วิธีทดสอบ

ค่าเริ่มต้นอ่าน `data/daily_returns.csv` และบันทึก CSV ไปที่ `data/`
ส่วน PNG กับ JSON ไปที่ `reports/` หากใช้ `--out-dir results`
จะบันทึกผลทุกชนิดรวมในโฟลเดอร์ที่ระบุแทน

1. แบ่งแถวตามวันที่เดิม: 70% แรกเป็น train และ 30% หลังเป็น test โดยไม่สุ่มวัน
   แบ่งก่อนจัดการข้อมูลหาย เพื่อให้ขอบเขตช่วงทดสอบไม่เลื่อนตามข้อมูลที่ขาด
2. **พอร์ต:** ใช้เฉพาะ train เลือก Sharpe สูงสุดจากหุ้น 4 จาก 6 ตัวทั้ง 15 ชุด
   น้ำหนักหุ้นละ 10–40% เพิ่มทีละ 10% รวม 660 แบบ หากมีข้อมูล train หาย
   ใช้เฉพาะวันฝึกที่ครบ 6 หุ้นเพื่อเปรียบเทียบทุกแบบบนวันเดียวกัน
   จากนั้นตรึงน้ำหนักเป้าหมายตลอด test และเปรียบเทียบกับน้ำหนักหุ้นละ 1/6
   สูตร log return ของพอร์ต `ln(1 + sum(weight * (exp(daily_log_return) - 1)))` หมายถึงปรับน้ำหนักกลับทุกวัน
   โดยยังไม่รวมค่าธรรมเนียม ภาษี และความคลาดเคลื่อนของราคาซื้อขาย
3. **VaR ของพอร์ต:** ค่าเริ่มต้นเป็น Historical VaR 95%/99% คำนวณจาก train
   และใช้เกณฑ์เดิมตลอด test เพื่อวัดจำนวนวันขาดทุนเกินระดับที่ตั้งไว้ก่อนทดสอบ
   เปลี่ยนวิธีด้วย `--var-method historical|parametric|average|max`
   เปลี่ยนเป้าหมายด้วย `--goal sharpe|min_var|min_vol|max_return`
   และ `--var-level` กำหนดระดับ VaR ที่ใช้จัดอันดับเมื่อเลือก `min_var`
4. **VaR รายหุ้น:** ทดสอบทั้ง Historical และ Parametric ที่ 95%/99%
   บนช่วง test เดียวกัน สำหรับวัน t ใช้เฉพาะ 126 แถวก่อนหน้า ตั้งแต่ t-126 ถึง t-1
   เลื่อนหน้าต่างทุกวัน และนำผลตอบแทนของวันทดสอบที่ผ่านไปแล้วมาใช้กับวันถัดไปได้
   ห้ามใช้ผลตอบแทนวัน t หรือวันอนาคตในการพยากรณ์วัน t
   เลือก 126 วันเพื่อให้ข้อมูลหนึ่งปีมีทั้งช่วงประมาณค่าและช่วงทดสอบ
   ค่า `--lookback` ต้องไม่เกินจำนวนแถว train
5. วันขาดทุนเกิน VaR คือ `Return < -VaR` (ทั้งสองค่าเป็นหน่วย log) ใช้เครื่องหมาย `<` อย่างเคร่งครัด
   เท่ากับเกณฑ์ไม่นับเป็น breach และคงเครื่องหมาย VaR ตามฟังก์ชันเดิม

แนวทางคำนวณ VaR จากข้อมูลก่อนวันทดสอบและเทียบกับผลตอบแทนที่เกิดขึ้นจริง
อ้างอิง [MathWorks: Value-at-Risk Estimation and Backtesting](https://www.mathworks.com/help/risk/value-at-risk-estimation-and-backtesting.html)
โดยโปรเจกต์เลือกหน้าต่าง 126 วันและใช้สูตร VaR ของโปรเจกต์เดิม

### ข้อมูลหายและการอ่านผล

- ใช้คอลัมน์ `_Return` หน่วยทศนิยม ตรวจวันที่เรียง ไม่ซ้ำ และค่าตัวเลขด้วยตัวอ่านเดิม
  ไม่เติมผลตอบแทนหรือเปลี่ยนค่าที่หายเป็นศูนย์
- ถ้ารายหุ้นมีข้อมูลไม่ครบ 126 แถวในหน้าต่าง ค่า VaR และ Breach วันนั้นเป็นช่องว่าง
  ไม่ย้อนหาแถวเก่ามาทดแทน ส่วนผลตอบแทนจริงที่หายจะไม่ถูกนับใน `Scored_Days`
- สำหรับพอร์ต ถ้าหุ้นที่มีน้ำหนักบวกขาดผลตอบแทน ให้ผลตอบแทนพอร์ตวันนั้นว่าง
  มูลค่าสะสมตั้งแต่วันนั้นเป็นค่าว่าง รวมถึง Total Return และ Max Drawdown ทั้งช่วง
  เพราะไม่ทราบเส้นทางมูลค่าที่ครบถ้วน หุ้นน้ำหนักศูนย์ไม่ทำให้พอร์ตขาดข้อมูล
- `backtest_missing_returns.csv` ระบุวันที่ หุ้น และช่วง train/test ที่ขาดข้อมูล
  วันซื้อขายที่ไม่มีแถวอยู่ใน CSV เลยจะอนุมานจากสคริปต์นี้ไม่ได้
- `Breach = 1` คือขาดทุนเกินเกณฑ์, `0` คือไม่เกิน, ช่องว่างคือประเมินไม่ได้
  `Breach_Rate_Pct = Breaches / Scored_Days * 100` โดยไม่นับวันที่ประเมินไม่ได้
  จำนวนที่คาดตามระดับความเชื่อมั่นคือ `Scored_Days * (1 - confidence)`
- CSV เป็น UTF-8 พร้อม BOM ค่า `_Pct` เป็นตัวเลข เช่น `6.93` หมายถึง `6.93%`
  เปิดใน Excel ด้วยรูปแบบ Number สรุปเก็บทศนิยม 4 ตำแหน่ง รายวันเก็บ 10 ตำแหน่ง
- ผลตอบแทนสะสมใช้ `expm1(sum(Return))` (เท่ากับ `exp(cumsum)` วันสุดท้าย - 1) ส่วน `Annual_Return_Pct`
  เป็นค่าเฉลี่ย log return รายวันคูณ 252 (เท่ากับ continuously compounded rate ต่อปี ไม่ใช่ CAGR แบบ simple);
  ความผันผวนใช้ sample std ของ log return คูณรากที่สองของ 252
  `Value_Index` = `exp(cumsum(Return))`
  Sharpe ใช้อัตราปลอดความเสี่ยงต่อปี 2% ปรับได้ด้วย `--rf`
- Drawdown วัดจากจุดสูงสุดก่อนหน้า รวมเงินเริ่มต้น 1 ด้วย ค่าติดลบแสดงการลดลง
  ค่าสถิติรายวันและ Sharpe ใช้วันที่มีผลตอบแทน โดยระบุจำนวนวันที่ขาดแยกไว้
- รายงานจำนวน breach และอัตราที่เกิดขึ้น ไม่สรุปผ่าน/ไม่ผ่านทางสถิติอัตโนมัติ
  โดยเฉพาะระดับ 99% ที่มีเหตุการณ์คาดหมายต่ำกว่า 1 ครั้งใน test 76 วัน
  จึงยังไม่เพียงพอจะสรุปว่าโมเดลแม่นยำหรือพอร์ตจะให้ผลเหมือนเดิมในอนาคต

### ไฟล์ผลลัพธ์ Backtest

ไฟล์ CSV ในตารางอยู่ใน `data/` ส่วนไฟล์ PNG และ JSON อยู่ใน `reports/`

| ไฟล์ | เนื้อหา |
| --- | --- |
| `backtest_portfolio_summary.csv` | 2 แถว เทียบพอร์ตที่เลือกกับ Equal_6: ผลตอบแทน ความเสี่ยง Drawdown และ breach |
| `backtest_stock_summary.csv` | 24 แถว: หุ้น 6 ตัว × 2 วิธี VaR × 2 ระดับความเชื่อมั่น |
| `backtest_portfolio_daily.csv` | ผลตอบแทน มูลค่าสะสม Drawdown และ breach ของแต่ละพอร์ตในแต่ละวัน |
| `backtest_stock_daily.csv` | ผลตอบแทนจริง VaR ช่วงข้อมูลที่ใช้ และ breach รายหุ้นทุกวัน |
| `backtest_weights.csv` | น้ำหนักหุ้นทั้ง 6 ตัวของพอร์ตที่เลือกและพอร์ตเทียบ หน่วยเปอร์เซ็นต์ |
| `backtest_missing_returns.csv` | รายการข้อมูลหาย; ถ้าไม่พบจะมีเฉพาะหัวตาราง |
| `backtest_portfolio.png` | กราฟมูลค่าพอร์ตเริ่มต้น 100 และ Drawdown ในช่วง test |
| `backtest_stock_var.png` | 6 กราฟย่อยของ Historical VaR พร้อมจุดวันที่ขาดทุนเกินเกณฑ์ |
| `backtest_run.json` | ช่วงวันที่ พารามิเตอร์ น้ำหนัก สมมติฐาน และ SHA-256 ของไฟล์ข้อมูลเข้า |

## 9. Grid Search แบบ Train / Validation / Final Test

```powershell
.\.venv\Scripts\python.exe src/sharpe_search.py
.\.venv\Scripts\python.exe -m unittest discover -s src -v
```

ขั้นตอนนี้ใช้ `data/daily_returns.csv` เดิมและชุดหุ้น 4 จาก 6 ตัวทั้ง 15 ชุด
เลือกเฉพาะวันที่ผลตอบแทนครบทั้ง 6 ตัวร่วมกันก่อนแบ่ง 50% Train, 20% Validation,
30% Final Test ตามเวลา โดยปัดขอบเขตลงที่ `floor(N*0.5)` และ `floor(N*0.7)`
รายงานค่าที่หายใน `sharpe_missing_returns.csv` ไม่มีการเติมค่า
หากตัดวันที่ข้อมูลหายออก การจำลองจะใช้เฉพาะผลตอบแทนของวันที่เหลือ
จึงไม่รวมกำไร/ขาดทุนของวันที่ขาด ควรใช้ข้อมูลครบเพื่อประเมินการถือจริงตลอดช่วง
ตัวอ่านรับวันที่ `YYYY-MM-DD` และ `D/M/YYYY` (วัน/เดือน/ปี) อย่างชัดเจน
ตรวจวันที่ซ้ำและลำดับเวลา ไม่สลับเดือนกับวันอัตโนมัติ

รอบหยาบใช้ Grid 5,8,11,...,35% กับหุ้นสามตัว แล้วให้อีกตัวรับส่วนที่เหลือ
สลับตัวรับครบสี่ตำแหน่ง เก็บน้ำหนัก 5–35% รวม 100% และตัดซ้ำด้วย integer percentages
เลือกน้ำหนักที่ Sharpe สูงสุดใน Train **5 อันดับต่อชุดหุ้น**
จึงมีผู้สมัครเข้า Validation สูงสุด **75 พอร์ต** จาก 15 ชุดหุ้น
จัดอันดับเฉพาะคะแนน Train ที่คำนวณได้ หากมีไม่ถึง 5 แบบให้ส่งเท่าที่มี
คอลัมน์ `Train_Rank` ระบุอันดับ 1–5 ภายในชุดหุ้นนั้น
ทุกช่วงรวม Train จำลอง buy and hold: เริ่มด้วยน้ำหนักที่กำหนด แล้วถือหน่วยลงทุนคงที่
ใช้ `exp(cumsum(log_return))` คำนวณมูลค่าหุ้นแต่ละตัว มูลค่าพอร์ต = ผลรวมมูลค่าถ่วงน้ำหนัก
และ log return รายวันของพอร์ต = `ln(wealth_t / wealth_{t-1})`
เริ่มจัดสรรเงินใหม่ที่ต้นแต่ละช่วง และปล่อยให้น้ำหนักเปลี่ยนตามมูลค่าโดยไม่ rebalance

เทียบ Sharpe ใน Validation กับหุ้นชุดเดียวกันน้ำหนักเริ่มต้น 25% ต่อตัว
เก็บเฉพาะพอร์ตที่ Sharpe ไม่น้อยกว่าพอร์ตอ้างอิง แล้วขยาย Grid รอบน้ำหนัก Train
±2 จุดเปอร์เซ็นต์ เพิ่มทีละ 1 จุดเปอร์เซ็นต์ จำกัด 5–35% และรวม 100%
ทำรอบละเอียดจากทุกอันดับที่ผ่าน Validation แล้วรวมและตัดน้ำหนักซ้ำภายในชุดหุ้นเดียวกัน
คอลัมน์ `Source_Train_Ranks` ระบุอันดับต้นทางทั้งหมด เช่น `1,2,4`
ใช้เกณฑ์ผ่านพอร์ตอ้างอิงเดิมกับผู้สมัครละเอียดทุกตัว เลือก Validation Sharpe สูงสุด 3 อันดับ
โดยเลือกน้ำหนักที่ได้ Validation Sharpe สูงสุดของแต่ละชุดหุ้นก่อน
จากนั้นเลือก 3 ชุดหุ้นที่คะแนนสูงสุด ทั้งสามพอร์ตต้องเป็นคนละชุดหุ้น
หุ้นบางตัวซ้ำกันระหว่างพอร์ตได้ แต่ห้ามเป็นชุดหุ้น 4 ตัวเดียวกัน
หากมีชุดหุ้นที่ผ่านไม่ถึง 3 ชุด ให้เลือกเท่าที่มี
หากคะแนนเท่ากันใช้ลำดับชุดหุ้นและน้ำหนักที่เรียงไว้เพื่อเลือกอย่างคงที่
หากไม่มีผู้ผ่าน จะบันทึกผลการคัดเลือกและหยุดโดยไม่ประเมิน Final Test

บันทึกทั้ง 3 พอร์ตใน `sharpe_locked_portfolio.csv` ก่อนเรียก Final Test เป็นชุดเดียวต่อการรันสำเร็จ
แต่ละพอร์ตถูกทดสอบหนึ่งครั้ง เทียบกับหุ้นชุดเดียวกันเริ่มต้น 25% ต่อตัวบนวันเดียวกัน
คอลัมน์ `Validation_Rank` เป็นอันดับก่อนทดสอบ และไม่จัดอันดับใหม่ตามผล Test
ไม่ใช้ Test ย้อนกลับไปปรับหุ้นหรือน้ำหนัก การรันคำสั่งซ้ำจะเขียนทับผลชื่อเดิม
ควรล็อกวิธีและพารามิเตอร์ไว้เมื่อดูผล Test แล้ว เพื่อรักษาสถานะ holdout

Sharpe ทุกคะแนนเป็น **รายวัน = mean(daily log return) / std(ddof=1)**, risk-free = 0%
ไม่ annualize; ความผันผวนศูนย์ได้ช่องว่างและรายงาน undefined ไม่ถือว่า Sharpe เป็นศูนย์
เงินเริ่มต้นค่าเริ่มต้น 100,000 เท่ากัน ปรับด้วย `--initial`
ผลตอบแทนสะสมเป็นเปอร์เซ็นต์ ความผันผวนเป็นเปอร์เซ็นต์ต่อวัน Sharpe ไม่มีหน่วย
ยังไม่หักต้นทุนซื้อขาย

ไฟล์ CSV ใน `data/`:

| ไฟล์ | รายละเอียด |
| --- | --- |
| `sharpe_splits.csv` | ช่วงวันที่และจำนวนวัน Train/Validation/Test |
| `sharpe_missing_returns.csv` | วันที่และหุ้นที่ไม่มีผลตอบแทน |
| `sharpe_train_validation.csv` | สูงสุด 75 แถว: 5 อันดับ Train ต่อชุดหุ้น น้ำหนักหน่วย % และคะแนน Train/Validation/Benchmark |
| `sharpe_refined_validation.csv` | น้ำหนักละเอียดที่ตัดซ้ำแล้ว อันดับ Train ต้นทาง คะแนนและสถานะผ่าน |
| `sharpe_locked_portfolio.csv` | สูงสุด 3 แถว หุ้น น้ำหนัก และคะแนนที่ล็อกก่อน Test พร้อม Validation_Rank |
| `sharpe_final_summary.csv` | สูงสุด 6 แถว: 3 พอร์ตและ Equal_4 ของแต่ละพอร์ต พร้อมอันดับ Validation และชื่อชุดหุ้น |
| `sharpe_final_daily.csv` | ผลตอบแทน มูลค่า และน้ำหนักปลายวัน แยกด้วย Validation_Rank และ Portfolio |

`reports/sharpe_final_test.png` มีกราฟย่อยสูงสุด 3 รูป แต่ละรูปเทียบพอร์ตหนึ่งอันดับ
กับ Equal_4 จากเงินตั้งต้นเดียวกัน แม้หลายอันดับใช้หุ้นชุดเดียวกันก็แสดง benchmark แยกในแต่ละคู่
และ `reports/sharpe_run.json` ระบุจำนวนผู้สมัคร จำนวนผ่าน วิธีคำนวณ และ hash ข้อมูลเข้า
ให้อ่านสถานะใน JSON ของการรันล่าสุดก่อนใช้ไฟล์ Final Test; หากรอบใหม่ไม่มีผู้ผ่าน
ไฟล์ Final Test จากรอบก่อนจะไม่ได้ถูกเขียนใหม่
`src/grid_search.py` และ `src/backtest.py` ยังคงเป็นขั้นตอนแบบเดิม
สำหรับวิธี 50/20/30 ที่อธิบายที่นี่ให้รัน `src/sharpe_search.py`

ผลรันวันที่ 17 พฤศจิกายน 2026 อยู่ในหัวข้อ 12

## 10. Monte Carlo VaR

สคริปต์ `src/monte_carlo.py` (ส่วน Simulation ของ Phase 2) จำลองผลตอบแทนพอร์ตหลายวันแล้ววัด VaR/CVaR

```powershell
.\.venv\Scripts\python.exe src/monte_carlo.py
.\.venv\Scripts\python.exe src/monte_carlo.py --sims 20000 --horizons 1 5 21 --seed 7 --method bootstrap --amount 500000
```

| ตัวเลือก | ค่าเริ่มต้น | ความหมาย |
| --- | --- | --- |
| `--sims` | 10000 | จำนวนเส้นทางจำลอง |
| `--horizons` | 1 10 21 | จำนวนวันซื้อขาย (ต้องมี 1 เพื่อสร้างไฟล์เทียบ) |
| `--seed` | 42 | seed ของตัวสุ่ม seed เดิมให้ผลเดิมทุกหลัก |
| `--confidences` | 0.95 0.99 | ระดับความเชื่อมั่น |
| `--amount` | 100000 | เงินลงทุน (บาท) ใช้แปลง VaR เป็นเงิน |
| `--method` | both | `normal`, `bootstrap` หรือ `both` |

### วิธีจำลอง

- **normal** (`simulate_normal`): ประมาณ mean vector และ covariance matrix (ddof=1) จาก log return รายวัน
  แล้วสุ่มทุกหุ้นพร้อมกัน `L @ z + mean` โดย L คือ Cholesky ของ covariance จึงรักษา correlation ระหว่างหุ้น
- **bootstrap** (`simulate_bootstrap`): สุ่ม "ทั้งแถว" (ทุกหุ้นวันเดียวกัน) จากวันจริงแบบใส่คืน
  รักษาทั้ง correlation และหางจริงของข้อมูล
- horizon หลายวัน: สุ่มทีละวันแล้วบวก log return ข้ามวัน ไม่ได้คูณ √horizon
  จำลองครั้งเดียวที่ horizon ยาวที่สุด horizon สั้นกว่าใช้วันแรก ๆ ของเส้นทางเดียวกัน
  และใช้เส้นทางหุ้นชุดเดียวกันกับทุกพอร์ต
- วันที่มีผลตอบแทนหายบางหุ้นถูกตัดทั้งวันก่อนประมาณค่า (ข้อมูลปัจจุบันไม่มีค่าหาย)

### รวมเป็นพอร์ต (`portfolio_paths`)

- `rebalance=True` (ปรับน้ำหนักทุกวัน): log return พอร์ตรายวันจาก `portfolio_log_returns()` แล้วบวกข้ามวัน
- `rebalance=False` (buy and hold): มูลค่าหุ้น = `exp(cumsum(r))` ถ่วงน้ำหนักเป็นมูลค่าพอร์ต
  log return สะสม = `ln(มูลค่าพอร์ต)` แบบเดียวกับ `sharpe_search.hold`
- VaR = `-quantile(log return สะสม, 1 - c)` แบบ linear เหมือน `historical_var`
  CVaR = ค่าลบของค่าเฉลี่ยผลลัพธ์ที่ ≤ quantile นั้น ทั้งสองอยู่ในหน่วย log
  เงินที่เสีย = `(1 - e^(-VaR)) × เงินลงทุน`

พอร์ตที่จำลอง

| พอร์ต | ที่มา | การถือ |
| --- | --- | --- |
| `GridSearch_Top1` | แถวแรกของ `data/grid_search_top.csv` | ปรับน้ำหนักทุกวัน |
| `Sharpe_Rank1`–`Sharpe_Rank3` | `data/sharpe_locked_portfolio.csv` | buy and hold |
| `Equal_6` | หุ้นละ 1/6 (benchmark เหมือน `backtest.py`) | ปรับน้ำหนักทุกวัน |

**ข้อควรระวัง: in-sample** mean, covariance และวันที่ใช้ bootstrap มาจากข้อมูลทั้ง 252 วัน
(2025-11-10 ถึง 2026-11-10) ซึ่งเป็นช่วงเดียวกับที่ใช้เลือกน้ำหนักพอร์ต ผลจึงมีแนวโน้มดูดีกว่าความจริง
และสมมติว่าการกระจายในอดีตใช้แทนอนาคตได้ แบบ normal ยังสมมติว่าแต่ละวันเป็นอิสระต่อกันและไม่มีหางหนา

### `var_methods.py`: วิธี `monte_carlo`

`var_by_method(series, c, "monte_carlo")` สุ่ม normal จาก mean/std ของ series ที่ส่งเข้ามา horizon 1 วัน
10,000 รอบ seed 42 (คงที่ ผลซ้ำได้) เลือกได้ด้วย `--var-method monte_carlo` ใน `grid_search.py`, `backtest.py`,
`export_dashboard_data.py` และ `--method monte_carlo` ใน `var_methods.py`
ค่าเริ่มต้นของทุกสคริปต์เดิมไม่เปลี่ยน ผลเดิมจึงเท่าเดิม
วิธีนี้จำลอง series พอร์ตเป็นตัวแปรเดียว ต่างจาก `monte_carlo.py` ที่จำลองหุ้นทุกตัวแล้วรวมเป็นพอร์ต

### ไฟล์ผลลัพธ์

| ไฟล์ | เนื้อหา |
| --- | --- |
| `data/monte_carlo_var.csv` | พอร์ต × วิธี × horizon × ความเชื่อมั่น: `VaR_Log_Pct`, `CVaR_Log_Pct`, เงินที่เสีย (`VaR_Loss_Amount`, `CVaR_Loss_Amount`), จำนวนรอบ, seed |
| `data/monte_carlo_compare.csv` | horizon 1 วัน: น้ำหนักและ VaR ของ Historical / Parametric / MC normal / MC bootstrap ทุกพอร์ต (หน่วย log %) |
| `reports/monte_carlo_paths.png` | มูลค่าพอร์ตตัวอย่าง 200 เส้น + percentile 5%, 50%, 95% (horizon 21 วัน) แยกพอร์ตและวิธี |
| `reports/monte_carlo_distribution.png` | histogram ผลตอบแทนสะสม 21 วัน พร้อมเส้น -VaR 95%/99% ของแต่ละวิธี |
| `reports/monte_carlo_run.json` | พารามิเตอร์, seed, น้ำหนักพอร์ต, สมมติฐาน, sha256 ของไฟล์ข้อมูลเข้า 3 ไฟล์, เวลาที่รัน |

ในไฟล์เทียบ Historical/Parametric คำนวณจาก log return รายวันจริงของพอร์ต (`portfolio_log_returns` ทั้ง 252 วัน)
สำหรับ 1 วัน buy and hold กับปรับน้ำหนักทุกวันเริ่มจากน้ำหนักเดียวกันจึงให้ผลเท่ากัน

### ผลรันวันที่ 7 ธันวาคม 2026 (log return, ค่าเริ่มต้น: 10,000 รอบ, seed 42)

VaR 1 วัน (log %) จาก `data/monte_carlo_compare.csv`

| พอร์ต | Hist 95 | Param 95 | MC normal 95 | MC bootstrap 95 | Hist 99 | Param 99 | MC normal 99 | MC bootstrap 99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GridSearch_Top1 | 1.3379 | 1.2009 | 1.2341 | 1.3459 | 1.7751 | 1.7597 | 1.8046 | 1.8530 |
| Sharpe_Rank1 | 1.4709 | 1.4841 | 1.4960 | 1.4892 | 2.3013 | 2.1497 | 2.1273 | 2.3839 |
| Sharpe_Rank2 | 1.5461 | 1.5539 | 1.5376 | 1.5712 | 2.3209 | 2.2479 | 2.2756 | 2.5844 |
| Sharpe_Rank3 | 1.2020 | 1.1615 | 1.1894 | 1.2191 | 1.5331 | 1.7037 | 1.7271 | 1.5595 |
| Equal_6 | 1.2087 | 1.2180 | 1.2218 | 1.2378 | 1.6915 | 1.7670 | 1.7717 | 1.6919 |

VaR 21 วัน จาก `data/monte_carlo_var.csv` (เงินลงทุน 100,000 บาท)

| พอร์ต | normal 95% | normal 99% | bootstrap 95% | bootstrap 99% |
| --- | ---: | ---: | ---: | ---: |
| GridSearch_Top1 | 3.1229% (3,074.68 บาท) | 5.5637% (5,411.75) | 3.1562% (3,106.91) | 5.9196% (5,747.78) |
| Sharpe_Rank1 | 4.6165% (4,511.53) | 7.7618% (7,468.18) | 4.9104% (4,791.76) | 7.9549% (7,646.70) |
| Sharpe_Rank2 | 4.9660% (4,844.68) | 7.6971% (7,408.34) | 5.0921% (4,964.58) | 8.2444% (7,913.69) |
| Sharpe_Rank3 | 2.8906% (2,849.21) | 5.2390% (5,104.15) | 2.9827% (2,938.66) | 5.5236% (5,373.78) |
| Equal_6 | 3.6777% (3,610.91) | 5.9504% (5,776.85) | 3.8941% (3,819.24) | 6.6483% (6,432.10) |

อ่านผล: MC normal ใกล้ Parametric และ MC bootstrap ใกล้ Historical ตามที่คาด เพราะใช้สมมติฐานเดียวกัน
ที่ 99% ระยะ 21 วัน bootstrap สูงกว่า normal ทุกพอร์ต (หางจริงหนากว่า bell curve)
ส่วนระยะ 1 วัน สูงกว่า 3 จาก 5 พอร์ต (Sharpe_Rank3 และ Equal_6 ต่ำกว่า)
VaR 21 วันน้อยกว่า VaR 1 วัน × √21 เพราะค่าเฉลี่ยผลตอบแทนในช่วง in-sample เป็นบวก
รันซ้ำด้วย seed เดิมได้ไฟล์ CSV เหมือนเดิมทุกไบต์

## 11. บันทึกการเปลี่ยนแปลง

เรียงจากใหม่ไปเก่า ตัวเลขทุกค่ามาจากไฟล์ใน `data/`, `reports/` หรือการรันจริงตามที่ระบุแหล่งไว้
โฟลเดอร์นี้ไม่มี git จึงเทียบโค้ดกับสำเนา `src/` ที่เก็บไว้ก่อนแก้รอบ log return
และกับคำอธิบายเดิมใน README

### 2026-12-07 — เพิ่ม Monte Carlo VaR (`monte_carlo.py`)

**เปลี่ยนอะไร:** เพิ่มการจำลอง Monte Carlo แบบ multivariate normal (Cholesky) และ bootstrap ทั้งแถว
horizon 1/10/21 วัน สำหรับพอร์ต GridSearch_Top1, Sharpe_Rank1–3 และ Equal_6 (รายละเอียดหัวข้อ 10)
และเพิ่มวิธี `"monte_carlo"` ใน `var_methods.METHODS` / `var_by_method` (horizon 1 วัน, 10,000 รอบ, seed 42)
**ทำไม:** ส่วน Simulation ของ Phase 2 ประเมิน VaR หลายวันโดยรักษา correlation ระหว่างหุ้น
**ไฟล์:**
- ใหม่: `src/monte_carlo.py`, `src/test_monte_carlo.py` (26 test), `data/monte_carlo_var.csv`,
  `data/monte_carlo_compare.csv`, `reports/monte_carlo_paths.png`, `reports/monte_carlo_distribution.png`,
  `reports/monte_carlo_run.json`
- `src/var_methods.py`: เพิ่ม `"monte_carlo"`, `MC_SIMS`, `MC_SEED`
- `src/export_dashboard_data.py` (`search`): เมื่อเลือก `monte_carlo` คำนวณ VaR ทีละชุดน้ำหนัก
  เพราะไม่มีสูตรแบบเวกเตอร์ (ไม่เช่นนั้น test ที่วนทุกวิธีใน `METHODS` จะ KeyError) วิธีเดิมไม่เปลี่ยน
- `src/test_parametric_var.py`: `test_unknown_method_raises` ใช้ชื่อ `"no_such_method"` แทน `"monte_carlo"`
  และ `test_methods_list` เพิ่ม `"monte_carlo"` ในชุดที่คาด (จำเป็นเพราะ METHODS เปลี่ยน)

**ผล:** ตัวเลข Monte Carlo อยู่ในหัวข้อ 10 ส่วนผลของสคริปต์เดิมไม่เปลี่ยน: รัน `historical_risk`, `parametric_var`, `var_methods`,
`grid_search`, `backtest`, `export_dashboard_data`, `export_returns_json`, `sharpe_search` ใหม่
แล้ว JSON ทั้งหมดและ CSV ใน `data/` ตรงกับไฟล์อ้างอิง ยกเว้น `historical_var.csv`, `parametric_var.csv`,
`var_comparison.csv` ที่ต่างเฉพาะตัวขึ้นบรรทัด (CRLF แทน LF) เนื้อหาเหมือนเดิมทุกตัวอักษร
โค้ดต้นฉบับก่อนแก้ก็เขียน CRLF เหมือนกัน จึงไม่ได้เกิดจากการแก้รอบนี้ ไฟล์เดิมของผู้ใช้ถูกคืนไว้แล้ว
**Test:** 104 → 130 ข้อ (เพิ่ม 26) ผ่านทั้งหมด

### 2026-12-06 — จัดหัวข้อ README ใหม่

**เปลี่ยนอะไร:** เรียงหัวข้อใหม่เป็น 11 หัวข้อพร้อมสารบัญ เพิ่มตารางภาพรวมขั้นตอน
รวมคำสั่งติดตั้งและรันไว้ในหัวข้อ 3 และย้ายผลรันที่บันทึกพร้อมวันที่ (simple return) ไปรวมในหัวข้อ 12
แก้ข้อความที่ล้าสมัย: มี `.venv` แล้ว, มี `reports/dashboard_data.json` และ `reports/returns_data.json` แล้ว,
`data/daily_returns.csv` ปัจจุบันเป็นวันที่ `YYYY-MM-DD` ทศนิยม 12 ตำแหน่ง
(รูปแบบ `D/M/YYYY` ทศนิยม 9 ตำแหน่งเป็นของ `daily_returns_simple.csv`) และแก้คำอ้างอิงหัวข้อให้ตรงตำแหน่งใหม่
**ไฟล์:** `README.md` เท่านั้น **ผล:** ไม่ได้แก้ตัวเลขผลรันใด ๆ

### 2026-12-06 — เปลี่ยนชื่อกราฟเป็น `daily_log_returns.png`

**เปลี่ยนอะไร:** เปลี่ยนชื่อ `reports/daily_returns.png` เป็น `reports/daily_log_returns.png`
เพื่อให้ชื่อไฟล์ตรงกับเนื้อหา (กราฟเป็น log return อยู่แล้ว: หัวกราฟ `Daily stock log returns ln(P_t / P_t-1)`)
เปลี่ยนชื่อไฟล์เดิมโดยไม่สร้างภาพใหม่ เนื้อหาภาพเหมือนเดิมทุกไบต์
**ไฟล์:** `src/data_loader.py` (`save_outputs` เขียนชื่อใหม่), `src/convert_to_log_returns.py` (คำอธิบาย),
`reports/daily_log_returns.png`, README ส่วนที่อธิบายสถานะปัจจุบัน
(บันทึกผลรัน 2026-11-11 ยังอ้างชื่อเดิมเพราะเป็นชื่อไฟล์ของรอบนั้น)
`data/daily_returns.csv` ใช้ชื่อเดิม เพราะสคริปต์ 9 ไฟล์อ่านไฟล์นี้ตามชื่อ
**ผล:** ตัวเลขไม่เปลี่ยน **Test:** ผ่าน 104 ข้อ

### 2026-12-06 — ตรวจหาโค้ดซ้ำ (รายงานเท่านั้น)

ตรวจไฟล์ใน `src/` หาฟังก์ชันซ้ำ, ฟังก์ชัน/ตัวแปร/import ที่ไม่ถูกใช้, สคริปต์ที่ทำงานซ้ำ, test ที่ซ้ำ
และไฟล์ผลลัพธ์ที่ไม่มีสคริปต์สร้างหรืออ่าน **ยังไม่ได้ลบหรือรวมโค้ดใด ๆ** รอการอนุญาตทีละรายการ
รายการที่ได้รับอนุญาตและแก้แล้วจะบันทึกเพิ่มในหัวข้อนี้

| รายการ | วันที่ | สถานะ | ไฟล์ | สิ่งที่แก้ | ตรวจผล |
| --- | --- | --- | --- | --- | --- |
| 14 | 2026-12-07 | แก้แล้ว | `src/export_dashboard_data.py:117` (`build_scenario`) | ลบตัวแปร `returns` ที่กำหนดค่าแล้วไม่ถูกใช้ (โค้ดใช้ `ctx["returns"]` อยู่แล้ว) | unittest ผ่าน 130 ข้อ (จำนวนไม่เปลี่ยน); รันสคริปต์ 8 ตัวใหม่ ไฟล์ใน `data/` และ JSON ใน `reports/` 25 ไฟล์ตรงกับผลของโค้ดก่อนแก้ทุกหลัก รวมลำดับ key; `src/returnsData.ts` เหมือนเดิม |

วิธีตรวจ: ผลอ้างอิงได้จากการรันโค้ดต้นฉบับ (สำเนาก่อนแก้) บนข้อมูลชุดเดียวกัน
ไฟล์ CSV เทียบหลังแปลงตัวขึ้นบรรทัด CRLF เป็น LF เพราะ pandas บน Windows เขียน CRLF ทั้งโค้ดเดิมและโค้ดใหม่
JSON เทียบหลังตัด `generated_at`, `input`, `input_path` ซึ่งเปลี่ยนทุกครั้งที่รัน

### 2026-12-06 — เปลี่ยน simple return เป็น log return (แก้โค้ดและรันผลใหม่แล้ว)

**เปลี่ยนอะไร:** ผลตอบแทนรายวันเปลี่ยนจาก `R = P_t / P_{t-1} - 1` เป็น `r = ln(P_t / P_{t-1})`
ทั้งโปรเจกต์ การรวมหุ้นเป็นพอร์ตแปลง log → simple → ถ่วงน้ำหนัก → log
การทบต้นเปลี่ยนจาก `cumprod(1 + R)` เป็น `exp(cumsum(r))` และ VaR/CVaR อยู่ในหน่วย log
รายละเอียดอยู่ในหัวข้อ 5 "Log return: สูตรและหน่วย"

**ทำไม:** log return บวกข้ามเวลาได้ (ผลรวมรายวัน = log return ทั้งช่วง) และไม่มีขอบล่าง
แต่ถ่วงน้ำหนักข้ามหุ้นตรง ๆ ไม่ได้ จึงต้องแปลงเป็น simple ก่อนรวมพอร์ตทุกจุด

**ไฟล์ที่แก้:**

- `src/`: `data_loader.py` (สูตรใหม่ + `log_to_simple`, `simple_to_log`, `portfolio_log_returns`,
  `growth_from_log`), `historical_risk.py`, `parametric_var.py` (เลิกตรวจ return ≥ -1),
  `grid_search.py`, `export_dashboard_data.py`, `backtest.py`, `sharpe_search.py`,
  `export_returns_json.py` (คำอธิบาย), `portfolioEngine.ts`
- ไฟล์ใหม่: `src/convert_to_log_returns.py` แปลง `data/daily_returns.csv` ครั้งเดียวและสำรองไฟล์เดิม
  เป็น `data/daily_returns_simple.csv`
- test: `test_data_loader.py`, `test_historical_risk.py`, `test_parametric_var.py`
  (รวมค่า `RealDataRegression`), `test_backtest.py`, `test_sharpe_search.py`
  ใน `test_backtest.py` เปลี่ยนค่าวันทดสอบ -0.037 (เท่าเกณฑ์ VaR พอดี) เป็น -0.036
  เพราะการแปลง log → simple → log อาจคลาดเคลื่อนระดับทศนิยมจนนับเป็น breach
- `data/`, `reports/`: รันใหม่ทั้งหมดด้วย log return แล้ว ได้แก่ `daily_returns.csv` (แปลงด้วย
  `convert_to_log_returns.py`), `historical_var.csv`, `parametric_var.csv`, `var_comparison.csv`,
  `grid_search_*.csv`, `backtest_*.csv`, `sharpe_*.csv`, กราฟ PNG ทั้งหมด, `backtest_run.json`,
  `sharpe_run.json`, `dashboard_data.json`, `returns_data.json`
- `src/returnsData.ts` สร้างใหม่จาก `export_returns_json.py` เป็น log return แล้ว ตรงกับ `portfolioEngine.ts`

**ผลที่เปลี่ยน:**

VaR รายหุ้น 1 วัน (% ต่อวัน) ข้อมูล 2025-11-10 ถึง 2026-11-10, 252 วัน
ค่าเดิมจาก `data/historical_var.csv` และ `data/parametric_var.csv`
ค่าใหม่จากการรัน `historical_risk.py` และ `parametric_var.py` บนข้อมูล log
(ตรงกับค่าที่คำนวณไว้ล่วงหน้าด้วย PowerShell ทุกหลัก)

| หุ้น | Hist 95% เดิม → ใหม่ | Hist 99% เดิม → ใหม่ | Param 95% เดิม → ใหม่ | Param 99% เดิม → ใหม่ |
| --- | ---: | ---: | ---: | ---: |
| ASML | 4.7340 → 4.8497 | 7.3040 → 7.5845 | 4.8309 → 4.8766 | 6.9176 → 6.9628 |
| META | 3.7703 → 3.8432 | 7.4561 → 7.7501 | 4.2581 → 4.2703 | 6.0420 → 6.0453 |
| KO | 1.5646 → 1.5770 | 2.2653 → 2.2916 | 1.8091 → 1.8075 | 2.6180 → 2.6129 |
| CVX | 2.4694 → 2.5004 | 4.0833 → 4.1693 | 2.3966 → 2.4109 | 3.4518 → 3.4669 |
| WMB | 2.5449 → 2.5778 | 4.6219 → 4.7326 | 2.6583 → 2.6794 | 3.7908 → 3.8149 |
| KHC | 2.9249 → 2.9685 | 3.8200 → 3.8954 | 2.8608 → 2.8733 | 4.0630 → 4.0744 |

ผลตอบแทนต่อปี (`mean × 252`) ลดลง เช่น ASML 51.80% → 40.00%,
META 11.99% → 3.46% ขณะที่ความผันผวนต่อปีแทบไม่เปลี่ยน (ASML 48.61% → 48.60%)

| ผล | ก่อน (simple) | หลัง (log) |
| --- | --- | --- |
| พอร์ตที่ `grid_search.py` เลือก (`data/grid_search_top.csv`) | ASML 20%, KO 40%, CVX 30%, WMB 10%; Train Sharpe 3.2740, Test Sharpe 1.6073 | พอร์ตเดิม; Train Sharpe 3.2109, Test Sharpe 1.5375 |
| พอร์ตที่ `backtest.py` เลือก (`data/backtest_weights.csv`) | ASML 20%, KO 40%, CVX 30%, WMB 10% | พอร์ตเดิม |
| Backtest ผลตอบแทน test (`data/backtest_portfolio_summary.csv`) | Selected 6.9280%, Equal_6 2.5514%; Sharpe 1.6073 / 0.5277 | ผลตอบแทนเท่าเดิม (6.9280% / 2.5514%); Sharpe 1.5375 / 0.4574 |
| Final Test อันดับ 1 ASML+META+CVX+KHC (`data/sharpe_final_summary.csv`) | 29/5/35/31: -1.6317% (Equal_4 -0.1983%) | น้ำหนักเดิม: -1.6317% (Equal_4 -0.1983%) |
| Final Test อันดับ 2 ASML+META+KO+KHC | 30/5/35/30: +1.4703% (Equal_4 +2.0881%) | น้ำหนักเดิม: +1.4703% (Equal_4 +2.0881%) |
| Final Test อันดับ 3 ASML+META+KO+CVX | ASML 22 / META 8 / KO 35 / CVX 35: +7.3242% (Equal_4 +5.4487%) | **ASML 21 / META 9** / KO 35 / CVX 35: +7.5423% (Equal_4 +5.4487%) |
| `sharpe_search.py` จำนวนผู้สมัคร (`reports/sharpe_run.json`) | ผ่าน Validation 40 จาก 75; ละเอียด 605 แบบ ผ่าน 593 | ผ่าน Validation 41 จาก 75; ละเอียด 644 แบบ ผ่าน 607 |

ผลตอบแทนสะสมของพอร์ตที่น้ำหนักเดิมเท่าเดิมทุกหลัก เพราะ `exp(cumsum(log))` ให้มูลค่าเท่ากับ
`cumprod(1 + R)` ส่วนที่เปลี่ยนคือค่าที่ใช้คะแนนจาก log return (Sharpe, VaR, ความผันผวน)
ซึ่งทำให้ `sharpe_search.py` เลือกน้ำหนักอันดับ 3 ต่างไป 1 จุดเปอร์เซ็นต์
Daily Sharpe ใน Final Test ก็เปลี่ยน เช่น อันดับ 3 จาก 0.1278 เป็น 0.1285

**Test:** ก่อนแก้มี 93 test, หลังแก้มี 104 test **ผ่านทั้ง 104 ข้อ**
(`python -m unittest discover -s src` บนข้อมูล log ที่แปลงแล้ว รวม `RealDataRegression`)
รันด้วย Python 3.13, pandas 3.x, numpy 2.x บนข้อมูลชุดเดิม 252 วัน (2025-11-10 ถึง 2026-11-10)
แปลงจาก simple ด้วย `ln(1 + R)` ไม่ได้ดาวน์โหลดราคาใหม่

### 2026-11-17 — `sharpe_search.py` แบบ Top 5 ต่อชุดหุ้น และล็อก 3 พอร์ต

**เปลี่ยนอะไร:** เลือก Train 5 อันดับต่อชุดหุ้น (สูงสุด 75 พอร์ต) เข้า Validation
ขยาย Grid ละเอียด ±2 จุด แล้วล็อก 3 พอร์ตจากคนละชุดหุ้นก่อนทดสอบ Final Test ครั้งเดียว
**ไฟล์:** `src/sharpe_search.py`, `src/test_sharpe_search.py`, `data/sharpe_*.csv` 7 ไฟล์,
`reports/sharpe_final_test.png`, `reports/sharpe_run.json`
**ผล:** (จาก `reports/sharpe_run.json` และ `data/sharpe_final_summary.csv`) หยาบ 30,600 แบบ,
ผ่าน Validation 40 จาก 75, ละเอียด 605 แบบ ผ่าน 593 แบบ; Final Test ดูตารางในหัวข้อ
12 (ผลรันวันที่ 17 พฤศจิกายน 2026) README เดิมไม่ได้บันทึกตัวเลขของวิธีคัดเลือกก่อนหน้า
จึงไม่มีค่าก่อนให้เทียบ
**Test:** ผ่าน 93 ข้อ (ตามที่บันทึกไว้)

### 2026-11-16 — เพิ่ม `backtest.py` และแก้ import

**เปลี่ยนอะไร:** Backtest พอร์ตที่เลือกจาก train เทียบ Equal_6 และ backtest VaR รายหุ้นแบบหน้าต่าง 126 วัน;
แก้ import ให้เรียก `historical_risk.py`
**ไฟล์:** `src/backtest.py`, `src/test_backtest.py`, `data/backtest_*.csv` 6 ไฟล์,
`reports/backtest_portfolio.png`, `reports/backtest_stock_var.png`, `reports/backtest_run.json`
**ผล:** พอร์ต ASML 20%, KO 40%, CVX 30%, WMB 10%; ผลตอบแทน test 6.9280% เทียบ Equal_6 2.5514%
(ตารางเต็มในหัวข้อ 12)
**Test:** ผ่าน 81 ข้อ (Backtest เพิ่ม 13 ข้อ)

### 2026-11-12 — Historical VaR รายหุ้น (`historical_risk.py`)

**ไฟล์:** `src/historical_risk.py`, `src/test_historical_risk.py`, `data/historical_var.csv`
**ผล:** VaR 95%/99% รายหุ้น (ตารางในหัวข้อ 12)
**Test:** ผ่าน 21 ข้อ แล้วเพิ่มเป็น 22 ข้อหลังปรับรูปแบบ CSV

### 2026-11-11 — ดึงราคาจริงย้อนหลัง 1 ปีและคำนวณผลตอบแทนรายวัน

**ไฟล์:** `src/data_loader.py`, `src/test_data_loader.py`, `data/daily_returns.csv`, `reports/daily_returns.png`
**ผล:** 252 วัน (2025-11-10 ถึง 2026-11-10) ไม่มีราคาขาด
**Test:** ผ่าน 15 ข้อ

### ไม่ทราบวันที่ (README เดิมไม่ได้ระบุ)

- ใช้ `remainder_weight_grid()` ร่วมกันใน `grid_search.py` และ `export_dashboard_data.py`
  (ดูหัวข้อ 7 "Grid ของน้ำหนัก")
- เพิ่ม `parametric_var.py`, `var_methods.py`, `grid_search.py`, `export_dashboard_data.py`,
  `export_returns_json.py`, `portfolioEngine.ts` (มีอยู่แล้วก่อน 2026-11-16 ตามหัวข้อ 8 Backtest)
- ย้ายไฟล์จากโฟลเดอร์หลักเข้า `src/`, `data/`, `reports/`
  ตามรายการใน `.cache/file-layout-before.json`

## 12. ผลรันรอบก่อน (simple return)

ผลในหัวข้อนี้เป็นตัวเลขของแต่ละรอบตามวันที่บันทึก คำนวณด้วย simple return ก่อนเปลี่ยนเป็น log return
คงไว้ตามเดิมเพื่อเทียบ ค่าปัจจุบันแบบ log return ดูหัวข้อ 11 (รายการ 2026-12-06)

### ผลรันข้อมูลจริงวันที่ 11 พฤศจิกายน 2026 (`data_loader.py`)

| รายการ | ผลลัพธ์ |
| --- | --- |
| แหล่งราคา | Yahoo Finance, `Adj Close` |
| ช่วงผลตอบแทน | 2025-11-10 ถึง 2026-11-10 รวมวันต้นและวันท้าย |
| วันราคาฐานก่อนเริ่มช่วง | 2025-11-07 |
| จำนวนวันซื้อขายใน CSV | 252 |
| จำนวนคอลัมน์ใน CSV | 13 รวม `Date` |
| ราคาที่ขาดหายในช่วงที่ตรวจ รวมวันราคาฐาน | 0 |
| วันที่ซ้ำ | 0 |
| การทดสอบอัตโนมัติ | ผ่าน 15 ข้อ |

ตรวจอ่าน CSV ที่บันทึกกลับแล้ว คอลัมน์ผลตอบแทนทั้ง 12 คอลัมน์เป็นตัวเลข
วันที่ตรงกับปฏิทินตลาด และ `_Return_Pct` เท่ากับ `_Return × 100`
ภายในความคลาดเคลื่อนจากการบันทึกทศนิยม 12 ตำแหน่ง
เปิดตรวจภาพ PNG แล้วมีกราฟย่อยครบทั้ง 6 หุ้น

ตัวอย่าง 5 แถวแรกเฉพาะ ASML เพื่อให้อ่านง่าย โดยแสดงทศนิยม 6 ตำแหน่ง
(ตารางนี้เป็น **simple return ของรอบก่อน** หลังแปลงแต่ละค่าจะเป็น ln(1 + R) เช่น 0.021466 → 0.021239)
ไฟล์ CSV มีคู่คอลัมน์ของหุ้นครบทั้ง 6 ตัวตามตารางด้านบน

| Date | ASML_Return | ASML_Return_Pct |
| --- | ---: | ---: |
| 2025-11-10 | 0.021466 | 2.146595 |
| 2025-11-11 | -0.015759 | -1.575883 |
| 2025-11-12 | 0.014583 | 1.458322 |
| 2025-11-13 | -0.016841 | -1.684145 |
| 2025-11-14 | -0.012629 | -1.262911 |

ไฟล์ผลลัพธ์จากการรันนี้อยู่ที่
`C:\Users\kjnc2\Downloads\data_analysis\data\daily_returns.csv`
และ `C:\Users\kjnc2\Downloads\data_analysis\reports\daily_returns.png`
ช่วงวันที่และจำนวนแถวจะปรับตามข้อมูลที่มีเมื่อรันใหม่

### ผลรันวันที่ 12 พฤศจิกายน 2026 (`historical_risk.py`)

ค่าใหม่แบบ log return ดูตารางเทียบในหัวข้อ 11 (รายการ 2026-12-06)
ใช้ข้อมูลผลตอบแทนเดิมช่วง 2025-11-10 ถึง 2026-11-10 ครบ 252 วันต่อหุ้น
ไม่พบผลตอบแทนขาดหาย การคำนวณ Historical VaR ครั้งแรกผ่านการทดสอบรวม 21 ข้อ
หลังปรับรูปแบบ CSV ได้เพิ่มการทดสอบหน่วยตัวเลขและระดับความเชื่อมั่นที่กำหนดเอง
รวมการทดสอบทั้งหมด 22 ข้อ

| หุ้น | VaR 95% ต่อวัน | VaR 99% ต่อวัน |
| --- | ---: | ---: |
| ASML | 4.7340% | 7.3040% |
| META | 3.7703% | 7.4561% |
| KO | 1.5646% | 2.2653% |
| CVX | 2.4694% | 4.0833% |
| WMB | 2.5449% | 4.6219% |
| KHC | 2.9249% | 3.8200% |

### ผลรันวันที่ 16 พฤศจิกายน 2026 (`backtest.py`)

ใช้ข้อมูล Yahoo Finance Adjusted Close ที่บันทึกเดิมใน `daily_returns.csv`
ช่วงผลตอบแทน 2025-11-10 ถึง 2026-11-10 รวม 252 วัน ไม่พบผลตอบแทนขาดหาย
train: 2025-11-10 ถึง 2026-07-24 จำนวน 176 วัน
test: 2026-07-27 ถึง 2026-11-10 จำนวน 76 วัน

พอร์ตที่เลือกจาก train: ASML 20%, KO 40%, CVX 30%, WMB 10%

| ผลในช่วง test ก่อนต้นทุน | พอร์ตที่เลือก | Equal_6 |
| --- | ---: | ---: |
| ผลตอบแทนสะสม | 6.9280% | 2.5514% |
| Sharpe ต่อปี | 1.6073 | 0.5277 |
| Max Drawdown | -6.5987% | -6.8375% |
| วันขาดทุนเกิน Historical VaR 95% จาก train | 4 | 8 |
| วันขาดทุนเกิน Historical VaR 99% จาก train | 2 | 1 |

ทดสอบป้องกันการใช้ข้อมูลอนาคตด้วยการเปลี่ยนผลตอบแทน test แล้วตรวจว่า
น้ำหนักที่เลือกไม่เปลี่ยน และเปลี่ยนผลตอบแทนวันนี้แล้วค่า VaR ที่พยากรณ์วันนี้ไม่เปลี่ยน
รวมกรณีข้อมูลหาย หน้าต่างย้อนหลังไม่ขยาย การทบต้น Drawdown เกณฑ์ breach
การคง 15 ชุดหุ้น และการเปิดอ่าน CSV/JSON/PNG ที่ส่งออก

ผลตรวจล่าสุด: ผ่าน `unittest` ทั้งหมด 81 ข้อ (Backtest เพิ่ม 13 ข้อ)
สคริปต์เดิมทั้ง Parametric VaR, การเปรียบเทียบ VaR, Grid Search และตัวส่งออก Dashboard
รันได้หลังแก้ import โดยตรวจไฟล์ชั่วคราวแยกจากผลลัพธ์เดิม
อ่าน CSV ผลจริงกลับครบ 6 ไฟล์ ตรวจตัวเลขทบต้นและจำนวน breach ซ้ำจากข้อมูลต้นทาง
และเปิดตรวจกราฟ PNG ทั้ง 2 รูปแล้ว

### ผลรันวันที่ 17 พฤศจิกายน 2026 (`sharpe_search.py`)

ผลรันแบบ Top 5 วันที่ 17 พฤศจิกายน 2026 (**ผลรอบก่อน ใช้ simple return**): Train 2025-11-10 ถึง 2026-05-12 (126 วัน),
Validation 2026-05-13 ถึง 2026-07-24 (50 วัน), Test 2026-07-27 ถึง 2026-11-10 (76 วัน)
ลองหยาบ 2,040 น้ำหนักต่อชุดหุ้น รวม 30,600 แบบ; ส่ง 75 พอร์ตเข้า Validation ผ่าน 40 พอร์ต
ลองละเอียดหลังตัดซ้ำ 605 แบบ ผ่าน 593 แบบ แล้วเลือก 3 พอร์ตจาก Validation
ทั้งสามพอร์ตเป็นคนละชุดหุ้น โดยมีน้ำหนักตามลำดับดังนี้:

| อันดับ Validation | ASML | META | KO | CVX | KHC | ผลตอบแทน Test | Equal_4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 29% | 5% | 0% | 35% | 31% | -1.6317% | -0.1983% |
| 2 | 30% | 5% | 35% | 0% | 30% | +1.4703% | +2.0881% |
| 3 | 22% | 8% | 35% | 35% | 0% | +7.3242% | +5.4487% |

พอร์ตอันดับ Validation 1 และ 2 ได้ผลตอบแทน Test ต่ำกว่า benchmark ของตัวเอง
ส่วนอันดับ 3 สูงกว่า โดยยังคงอันดับตาม Validation ไม่ใช้ผล Test จัดอันดับใหม่
รอบนี้ใช้ช่วง Test เดิมที่เคยรายงานแล้ว จึงเป็นผลทดสอบซ้ำหลังเปลี่ยนวิธีคัดเลือก
ไม่ใช่ชุดข้อมูลทดสอบใหม่ที่ยังไม่เคยเห็น โค้ดยังเลือกหุ้นและน้ำหนักจาก Train/Validation เท่านั้น
ตรวจ Top 5 แยกแต่ละชุดหุ้น การจัดอันดับจาก Train และการตัดชุดละเอียดซ้ำแล้ว
ชุดทดสอบทั้งหมดผ่าน 93 ข้อ รวมการเลือก 3 อันดับโดยใช้เฉพาะ Validation
การเลือกคนละชุดหุ้นแม้ชุดเดียวมีหลายน้ำหนักคะแนนสูง การมีผู้ผ่านไม่ครบ 3 ชุด
และการใช้วันทดสอบเดียวกันในทุกคู่
