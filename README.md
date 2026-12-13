# Risk Analysis: ผลตอบแทนรายวัน, VaR และ Backtest

วิเคราะห์ความเสี่ยงของหุ้น 6 ตัว ได้แก่ JNJ, DUK, KO, WM, WMT และ KHC
จากราคาปิดปรับปรุง (Adj Close) ย้อนหลัง 5 ปี (2021-12-07 ถึง 2026-12-07, 1,255 วันซื้อขาย)
ทั้งโปรเจกต์ใช้ **log return** `r = ln(P_t / P_{t-1})`

## สารบัญ

1. [ภาพรวม](#1-ภาพรวม)
2. [โครงสร้างโฟลเดอร์และไฟล์](#2-โครงสร้างโฟลเดอร์และไฟล์)
3. [ติดตั้งและรัน](#3-ติดตั้งและรัน)
4. [ข้อมูลราคาและผลตอบแทนรายวัน](#4-ข้อมูลราคาและผลตอบแทนรายวัน)
5. [Log return: สูตรและหน่วย](#5-log-return-สูตรและหน่วย)
6. [Historical และ Parametric VaR รายหุ้น](#6-historical-และ-parametric-var-รายหุ้น)
7. [Grid ของน้ำหนัก](#7-grid-ของน้ำหนัก)
8. [Backtest พอร์ตและ VaR รายหุ้น](#8-backtest-พอร์ตและ-var-รายหุ้น)
9. [Grid Search แบบ Train / Validation / Final Test](#9-grid-search-แบบ-train--validation--final-test)
10. [Monte Carlo VaR](#10-monte-carlo-var)
11. [Dashboard](#11-dashboard)
12. [ML Regime Detection (Phase 2)](#12-ml-regime-detection-phase-2)
13. [ผลรันล่าสุด](#13-ผลรันล่าสุด)

## 1. ภาพรวม

แต่ละขั้นเป็นสคริปต์ใน `src/` อ่านผลตอบแทนจาก `data/daily_returns.csv` ยกเว้นขั้นแรกที่สร้างไฟล์นี้

| ขั้น | สคริปต์ | ทำอะไร | ผลลัพธ์หลัก |
| --- | --- | --- | --- |
| 1 | `data_loader.py` | ดึงราคาและคำนวณ log return รายวัน เก็บชุดหุ้น 4 จาก 6 ตัวทั้ง 15 ชุดไว้ใน `groups` | `data/daily_returns.csv`, `reports/daily_log_returns.png` |
| 2 | `historical_risk.py` | Historical VaR ระยะ 1 วันรายหุ้น 95% และ 99% | `data/historical_var.csv` |
| 3 | `parametric_var.py`, `var_methods.py` | Parametric VaR และเปรียบเทียบวิธี VaR | `data/parametric_var.csv`, `data/var_comparison.csv` |
| 4 | `grid_search.py` | เลือกชุดหุ้นและน้ำหนักจากข้อมูล train (70/30) | `data/grid_search_results.csv`, `data/grid_search_top.csv` |
| 5 | `sharpe_search.py` | คัดพอร์ตแบบ Train / Validation / Final Test (buy and hold) แล้วล็อก 3 พอร์ต | `data/sharpe_*.csv`, `reports/sharpe_final_test.png`, `reports/sharpe_run.json` |
| 6 | `backtest.py` | backtest VaR ของ 3 พอร์ตที่ล็อกไว้บนช่วง Final Test เดียวกัน และ backtest VaR รายหุ้น | `data/backtest_*.csv`, `reports/backtest_*.png`, `reports/backtest_run.json` |
| 7 | `monte_carlo.py` | Monte Carlo VaR/CVaR หลายวัน (normal และ bootstrap) ของพอร์ตที่เลือก | `data/monte_carlo_*.csv`, `reports/monte_carlo_*.png`, `reports/monte_carlo_run.json` |
| 8 | `export_dashboard_data.py`, `export_returns_json.py` | ส่งออกข้อมูลให้ Dashboard (`portfolioEngine.ts`) | `reports/dashboard_data.json`, `reports/returns_data.json`, `src/returnsData.ts` |
| 9 | `ml_regime/code/*.py` | Phase 2: แบ่งสภาวะตลาด (HMM / K-Means) จาก SPY + VIX และวิเคราะห์ VaR ตาม regime | `ml_regime/data/*.csv`, `ml_regime/reports/` |

## 2. โครงสร้างโฟลเดอร์และไฟล์

```text
Final-project/
├── src/                  โค้ด Python หลัก, TypeScript (Dashboard engine) และ test_*.py
├── data/                 ไฟล์ CSV ทั้งข้อมูลเข้าและผลลัพธ์ของ Phase 1
├── reports/              กราฟ PNG และรายงาน JSON ของ Phase 1
├── feature/              ไฟล์ราคา Investing.com และสคริปต์สร้าง 35 features (features_v2.py)
├── ml_regime/            Phase 2: ML Regime Detection (Gaussian HMM, K-Means, Kupiec backtest)
├── README.md
└── requirements.txt
```

คำสั่งด้านล่างรันจากโฟลเดอร์หลักนี้ สคริปต์หาตำแหน่งข้อมูลเริ่มต้นจากที่ตั้งไฟล์โค้ด
จึงกด Run Python File ใน VS Code ได้แม้ working directory ต่างกัน
หากระบุ `--prices`, `--returns` หรือพาธผลลัพธ์เอง ให้ระบุพาธจาก working directory ที่ใช้อยู่

### ไฟล์ในโปรเจกต์

- `src/data_loader.py` ดึงราคา ตรวจข้อมูล คำนวณ log return สร้าง CSV และกราฟ
  กำหนดรายชื่อหุ้น (`stocks`) และช่วงข้อมูล (`WINDOW_YEARS = 5`) ไว้ที่นี่ที่เดียว
  พร้อมฟังก์ชัน `log_to_simple`, `simple_to_log`, `portfolio_log_returns`, `growth_from_log`
- `data/daily_returns.csv` ตารางผลตอบแทนสองหน่วยสำหรับหุ้นทั้ง 6 ตัว
- `data/sample_prices.csv` ราคาตัวอย่าง 5 วันสำหรับตรวจสูตรและกรณีราคาหาย
- `reports/daily_log_returns.png` กราฟ log return รายวันแบบ 3 แถว × 2 คอลัมน์
- `src/historical_risk.py` Historical VaR รายหุ้น
- `src/parametric_var.py`, `src/var_methods.py` Parametric VaR และเปรียบเทียบวิธี VaR
- `src/grid_search.py` เลือกชุดหุ้นและน้ำหนักจากข้อมูล train
- `src/backtest.py` backtest VaR ของพอร์ตที่ล็อกจาก `sharpe_search.py` และ VaR รายหุ้น
- `src/sharpe_search.py` วิธี Train/Validation/Final Test แบบ buy and hold
- `src/monte_carlo.py` Monte Carlo VaR/CVaR
- `src/export_dashboard_data.py` สร้าง `reports/dashboard_data.json`
- `src/export_returns_json.py` สร้าง `reports/returns_data.json` และเขียนทับ `src/returnsData.ts`
- `src/portfolioEngine.ts`, `src/returnsData.ts` โค้ดและข้อมูลสำหรับ Dashboard (เอนจินคำนวณฝั่งเบราว์เซอร์แบบ zero-dependency TypeScript)
- `src/test_*.py` ชุดทดสอบของแต่ละสคริปต์ (143 ข้อ)
- `feature/features_v2.py` สร้าง `feature/ml_features_6stocks.csv` (35 features + 3 targets; เตรียมไว้สำหรับงาน predictive ML ต่อไป)
- `ml_regime/` งาน Phase 2 แบ่งสภาวะตลาดด้วย Gaussian HMM และวิเคราะห์ VaR ตาม regime (อ่านรายละเอียดใน `ml_regime/README.md` และ `ml_regime/ML_EXPLANATION.md`)
- `requirements.txt` และ `ml_regime/requirements.txt` เวอร์ชันไลบรารีสำหรับติดตั้ง environment

## 3. ติดตั้งและรัน

คำสั่งทั้งหมดรันใน PowerShell จากโฟลเดอร์หลักของโปรเจกต์

### ติดตั้ง environment

รองรับ **Python 3.11 ขึ้นไป** (ทดสอบบน Python 3.13) ไลบรารีหลักคือ pandas, numpy, yfinance, matplotlib และ exchange_calendars (ส่วน Phase 2 `ml_regime/` ใช้ scikit-learn, hmmlearn และ scipy เพิ่มเติม)

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# หากต้องการรันส่วน Phase 2 (ml_regime/) ด้วย:
.\.venv\Scripts\python.exe -m pip install -r ml_regime/requirements.txt
```

### ดึงราคาใหม่

```powershell
.\.venv\Scripts\python.exe src/data_loader.py
```

ดึงราคา 5 ปีล่าสุดจาก Yahoo Finance และเขียนทับ `data/daily_returns.csv`
ตัวเลขทุกขั้นถัดไปจะเปลี่ยนตามวันที่ดึง รายละเอียดอยู่ในหัวข้อ 4

### รันทุกสคริปต์ตามลำดับ

ใช้ `data/daily_returns.csv` ที่มีอยู่ ไม่ดาวน์โหลดราคาใหม่

```powershell
.\.venv\Scripts\python.exe src/historical_risk.py
.\.venv\Scripts\python.exe src/parametric_var.py
.\.venv\Scripts\python.exe src/var_methods.py
.\.venv\Scripts\python.exe src/grid_search.py
.\.venv\Scripts\python.exe src/export_dashboard_data.py
.\.venv\Scripts\python.exe src/export_returns_json.py
.\.venv\Scripts\python.exe src/sharpe_search.py
.\.venv\Scripts\python.exe src/backtest.py --portfolio-file data/sharpe_locked_portfolio.csv   # ต้องรันหลัง sharpe_search.py
.\.venv\Scripts\python.exe src/monte_carlo.py      # ต้องรันหลัง grid_search.py และ sharpe_search.py
```

### รันการทดสอบ

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s src -v
```

ผลล่าสุด: ผ่านครบทั้ง 143 ข้อ

### รัน Phase 2: ML Regime Detection (`ml_regime/`)

รันจากโฟลเดอร์ `ml_regime` หลังติดตั้ง `ml_regime/requirements.txt` แล้ว:

```powershell
cd ml_regime
..\.venv\Scripts\python.exe code\data_check.py
..\.venv\Scripts\python.exe code\regime_detection.py
..\.venv\Scripts\python.exe code\regime_portfolio_analysis.py
```

## 4. ข้อมูลราคาและผลตอบแทนรายวัน

สคริปต์ `src/data_loader.py`

### แหล่งราคาและช่วงวันที่

- ใช้ Yahoo Finance ผ่าน yfinance ด้วย `auto_adjust=False` และเลือก `Adj Close`
  ราคาจึงปรับทั้งการแตกหุ้นและเงินปันผลแล้ว
- ใช้ปฏิทิน `XNYS` ของ exchange_calendars สำหรับวันซื้อขายของหุ้นสหรัฐฯ ทั้ง 6 ตัว
  เลือกเฉพาะวันที่ตลาดปิดแล้ว และสิ้นสุดที่วันล่าสุดซึ่งราคาครบทั้ง 6 ตัว
- ช่วงผลตอบแทนเริ่มตั้งแต่วันซื้อขายแรกที่ตรงกับหรือถัดจากวันที่สิ้นสุดลบ `WINDOW_YEARS` (5) ปีปฏิทิน
  ดึงแถวราคาของวันซื้อขายก่อนเริ่มช่วงเพิ่มอีกหนึ่งวัน แล้วตัดแถวนี้ออกหลังคำนวณ
  เพื่อให้ผลตอบแทนแถวแรกคำนวณได้
- เพิ่มแถวว่างให้วันซื้อขายที่หายจากข้อมูลทั้งหมดก่อนคำนวณ และรายงานหุ้น/วันที่ของราคาที่ขาด
- เมื่อดึงข้อมูลล้มเหลว โปรแกรมแสดงสาเหตุและจบด้วยสถานะผิดพลาด โดยไม่เขียนทับไฟล์เดิม

### ข้อมูลเข้าแบบไฟล์ในเครื่อง

```powershell
.\.venv\Scripts\python.exe src/data_loader.py --prices data/sample_prices.csv
```

- CSV มีคอลัมน์ `Date,JNJ,DUK,KO,WM,WMT,KHC` เช่น `sample_prices.csv`
  แต่ละแถวเป็นวันซื้อขาย เรียงจากเก่าไปใหม่ ราคาควรเป็นราคาปิดปรับปรุง
- ต้องมีคอลัมน์หุ้นครบทั้ง 6 ตัว วันที่ถูกต้อง ไม่ซ้ำ และเรียงขึ้น
  ราคาต้องเป็นตัวเลขบวกที่มีค่าจำกัด มิฉะนั้นแจ้งข้อผิดพลาด
- ช่องราคาว่างเก็บเป็น NaN และรายงานวัน/หุ้นที่ขาด ไม่เติมหรือตัดแถวออก
  ผลตอบแทนของวันที่ราคาหายและวันซื้อขายถัดไปจะเป็น NaN
- ตัวอย่างจาก `sample_prices.csv`: JNJ 100 → 102 ได้ ln(1.02) = 0.019803
  วันที่ 2026-11-04 ราคาหาย จึงได้ NaN ทั้งวันที่ 4 และ 5

ทั้งโหมดราคาจริงและโหมด `--prices` เขียนทับ `data/daily_returns.csv`
กับ `reports/daily_log_returns.png` ทุกครั้งที่รันสำเร็จ

### คอลัมน์ใน `daily_returns.csv`

คอลัมน์ `Date` ใช้รูปแบบ `YYYY-MM-DD` และแต่ละหุ้นมีสองคอลัมน์

| คอลัมน์ | ความหมาย |
| --- | --- |
| `<หุ้น>_Return` | log return ทศนิยม เช่น 0.019803 |
| `<หุ้น>_Return_Pct` | log return × 100 เช่น 1.980263 |

ทศนิยม 12 ตำแหน่ง เข้ารหัส UTF-8 พร้อม BOM และไม่มีเครื่องหมาย `%` ในช่องตัวเลข
แปลงกลับเป็น simple return ด้วย `e^r - 1` (Excel: `=EXP(x)-1`)

แหล่งข้อมูลคือ [Yahoo Finance](https://finance.yahoo.com/)
ดึงผ่าน [yfinance](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html)
และตรวจวันซื้อขายด้วย [exchange_calendars](https://github.com/gerrymanoim/exchange_calendars)

## 5. Log return: สูตรและหน่วย

```text
r = ln(P_t / P_{t-1}) = ln(1 + R)          R = e^r - 1
```

- **การทบต้น** ใช้ `exp(cumsum(r))` ทุกที่ (equity, drawdown, value_index)
  ผลตอบแทนรวม = `expm1(sum(r))` รายงานเป็นเปอร์เซ็นต์ปกติเพื่ออ่านเป็นกำไร/ขาดทุนจริง
- ผลตอบแทนต่อปี = `mean(r) × 252`, ความผันผวน = `std(r) × √252`, Sharpe คำนวณจาก log return

### ทำไมรวมพอร์ตต้องแปลงก่อน

log return **บวกข้ามเวลาได้** แต่ **ถ่วงน้ำหนักข้ามหุ้นไม่ได้**
เพราะมูลค่าพอร์ตเป็นผลรวมของมูลค่าหุ้น จึงต้องแปลงเป็น simple → ถ่วงน้ำหนัก → แปลงกลับ

```text
r_portfolio = ln(1 + Σ w_i (e^{r_i} - 1))
```

ตัวอย่าง: พอร์ต 50/50 ที่หุ้นหนึ่ง +10% อีกหุ้น -10% ต้องได้ 0
ถ้าเอา log return คูณน้ำหนักตรง ๆ จะได้ 0.5 × (ln 1.1 + ln 0.9) = -0.50% ซึ่งผิด

- `grid_search.py`, `export_dashboard_data.py` และ VaR ช่วง train ของ `backtest.py` (ปรับน้ำหนักทุกวัน) ใช้สูตรนี้
- `sharpe_search.py` และช่วง test ของ `backtest.py --portfolio-file` (buy and hold): มูลค่าหุ้น = `exp(cumsum(r))`, มูลค่าพอร์ต = ผลรวมมูลค่าถ่วงน้ำหนัก,
  log return รายวันของพอร์ต = `ln(wealth_t / wealth_{t-1})`
- `portfolioEngine.ts` (dashboard): `Math.expm1` ถ่วงน้ำหนักแล้ว `Math.log1p` กลับ

### หน่วยของ VaR

VaR และ CVaR อยู่ใน **หน่วย log return** การนับวันที่ขาดทุนเกิน VaR ใช้ `r < -VaR`
แปลงเป็นเงินที่เสียจริงด้วย

```text
สัดส่วนเงินที่เสีย = 1 - e^(-VaR)        เงินที่เสีย = (1 - e^(-VaR)) × เงินลงทุน
```

เช่น VaR = 2.36% (log) → เสียเงิน 1 - e^-0.0236 = 2.33% ของเงินลงทุน

## 6. Historical และ Parametric VaR รายหุ้น

```powershell
.\.venv\Scripts\python.exe src/historical_risk.py
.\.venv\Scripts\python.exe src/parametric_var.py
.\.venv\Scripts\python.exe src/var_methods.py
```

**Historical VaR** ใช้ผลตอบแทนในอดีตทั้งหมด ให้น้ำหนักแต่ละวันเท่ากัน

```text
VaR = -quantile(log return, 1 - c)        (numpy method="linear" = Excel PERCENTILE.INC)
```

**Parametric VaR** สมมติว่าผลตอบแทนแจกแจงปกติ

```text
VaR = -(mean + z × std)        z = NormInv(1 - c), std ใช้ ddof=1
```

`var_methods.py` มีวิธี `historical`, `parametric`, `average` (เฉลี่ยสองวิธี), `max` (ค่าที่สูงกว่า)
และ `monte_carlo` (normal ตัวแปรเดียว 10,000 รอบ seed 42) เลือกได้ด้วย `--var-method` ในสคริปต์ที่เกี่ยวข้อง

ผลลัพธ์ `historical_var.csv`, `parametric_var.csv`, `var_comparison.csv` มีหุ้นละหนึ่งแถว
ค่า VaR เป็นเปอร์เซ็นต์แบบตัวเลข เช่น `2.3612` หมายถึง log return -2.3612% ต่อ 1 วันซื้อขาย
ข้อมูล 1,255 วันทำให้ VaR 99% อิงหางล่างราว 12–13 วัน

## 7. Grid ของน้ำหนัก

`remainder_weight_grid()` (ใช้ร่วมกันใน `grid_search.py` และ `export_dashboard_data.py`)
เพิ่มน้ำหนักจากค่าต่ำสุดตามขั้นที่กำหนดกับหุ้นสามตัว แล้วให้อีกตัวรับส่วนที่เหลือจนครบ 100%
ผลัดตัวรับทั้งสี่ตำแหน่งและตัดชุดซ้ำ ใช้หน่วยจำนวนเต็มจึงไม่ปัดขั้น 3% เป็น 3.0303%

| น้ำหนักสูงสุด | ชุดน้ำหนักต่อกลุ่ม (ขั้น 10%, ต่ำสุด 10%) | พอร์ตทั้งหมด (15 กลุ่ม) |
| --- | --- | --- |
| 30% | 10 | 150 |
| 40% (ค่าเริ่มต้น) | 44 | 660 |
| 50% | 68 | 1,020 |

### กฎของ `grid_search.py`

- ตัดวันที่มีหุ้นตัวใดไม่มีข้อมูล แล้วแบ่งตามเวลา Train 70% / Test 30%
- เลือกหุ้น 4 จาก 6 ตัว (15 กลุ่ม) น้ำหนักต่อตัว 10–40% ขั้น 10% รวม 100% ไม่ short
- ค้นหาบน Train เท่านั้น จัดอันดับตาม `--goal`:
  `sharpe` (Sharpe สูงสุด), `min_var` (VaR ต่ำสุด), `min_vol` (ความผันผวนต่ำสุด), `max_return`
- ตั้งเพดาน VaR ได้ด้วย `--max-var`
- เก็บ Top 10 จาก Train แล้ววัดผลบน Test โดยไม่จัดอันดับใหม่

## 8. Backtest พอร์ตและ VaR รายหุ้น

```powershell
.\.venv\Scripts\python.exe src/backtest.py --portfolio-file data/sharpe_locked_portfolio.csv
```

ช่วง Final Test ใช้ได้ครั้งเดียว `backtest.py` จึง **ไม่เลือกพอร์ตใหม่** แต่อ่าน 3 พอร์ตที่
`sharpe_search.py` ล็อกไว้ก่อนเปิด Final Test แล้วเพิ่มส่วนที่ Final Test ยังไม่มี คือการ backtest VaR

1. แบ่งแถวตามวันที่: 70% แรก (Train + Validation ของ `sharpe_search.py`, 878 วัน) และ 30% หลังเป็น test
   ถ้ามี `sharpe_splits.csv` อยู่โฟลเดอร์เดียวกับไฟล์พอร์ต สคริปต์จะตรวจว่าวันเริ่ม test ตรงกับ Final Test
   ถ้าไม่ตรงจะหยุดทำงาน
2. **พอร์ต:** `Sharpe_Rank1`–`3` เทียบกับ `Equal_4_RankN` (หุ้นชุดเดียวกันตัวละ 25%) และ `Equal_6`
   ถือแบบ buy and hold (สูตรเดียวกับ `sharpe_search.hold`) ผลตอบแทนและ `Daily_Sharpe` จึงตรงกับ
   `sharpe_final_summary.csv` ยังไม่รวมค่าธรรมเนียมและภาษี
3. **VaR ของพอร์ต:** Historical VaR 95%/99% คำนวณจากผลตอบแทน 878 วันก่อน test ที่น้ำหนักเริ่มต้น
   แล้วใช้เกณฑ์เดิมตลอด test
4. **VaR รายหุ้น:** Historical และ Parametric ที่ 95%/99% สำหรับวัน t ใช้เฉพาะ 126 แถวก่อนหน้า
   (t-126 ถึง t-1) เลื่อนหน้าต่างทุกวัน ไม่ใช้ข้อมูลวัน t หรืออนาคต
5. วันขาดทุนเกิน VaR คือ `Return < -VaR` จำนวนที่คาดคือ `Scored_Days × (1 - confidence)`

`Sharpe` เป็นรายปี อัตราปลอดความเสี่ยง 2% (`--rf`) ส่วน `Daily_Sharpe` = mean / std รายวัน rf = 0%
ใช้นิยามเดียวกับ `sharpe_search.py`
Drawdown วัดจากจุดสูงสุดก่อนหน้า รวมเงินเริ่มต้น 1 ด้วย

**โหมดเดิม (ไม่มี `--portfolio-file`):** เลือกพอร์ต Sharpe สูงสุดจาก 660 แบบบน 70% แรกด้วย grid search
แล้วปรับน้ำหนักทุกวัน (`--holding` เปลี่ยนได้) โหมดนี้ไม่มี validation จึงใช้เป็นตัวอย่างประกอบเรื่อง overfit
ไม่ใช่ผลหลัก ถ้ารันโหมดนี้ให้ใช้ `--out-dir` แยกโฟลเดอร์ เพื่อไม่ให้เขียนทับผลหลัก

| ไฟล์ | เนื้อหา |
| --- | --- |
| `backtest_portfolio_summary.csv` | 8 แถว: พอร์ตที่ล็อก 3 ตัว, Equal_4 ของแต่ละตัว, Equal_6 และ SPY benchmark: ผลตอบแทน ความเสี่ยง Drawdown และ breach |
| `backtest_stock_summary.csv` | 24 แถว: หุ้น 6 ตัว × 2 วิธี VaR × 2 ระดับความเชื่อมั่น |
| `backtest_portfolio_daily.csv` | ผลตอบแทน มูลค่าสะสม Drawdown และ breach รายวัน |
| `backtest_stock_daily.csv` | ผลตอบแทนจริง VaR และ breach รายหุ้นทุกวัน |
| `backtest_weights.csv` | น้ำหนักของพอร์ตที่เลือกและพอร์ตเทียบ |
| `backtest_missing_returns.csv` | รายการข้อมูลหาย; ถ้าไม่พบจะมีเฉพาะหัวตาราง |
| `backtest_portfolio.png`, `backtest_stock_var.png` | กราฟมูลค่าพอร์ต/Drawdown (เทียบ Equal_4, Equal_6 และ SPY) และ VaR รายหุ้นพร้อมจุด breach |
| `backtest_run.json` | ช่วงวันที่ พารามิเตอร์ น้ำหนัก และ SHA-256 ของไฟล์ข้อมูลเข้า |

## 9. Grid Search แบบ Train / Validation / Final Test

```powershell
.\.venv\Scripts\python.exe src/sharpe_search.py
.\.venv\Scripts\python.exe src/sharpe_search.py --stability-z 2 --max-sharpe-gap 0.1
```

- เลือกเฉพาะวันที่ผลตอบแทนครบทั้ง 6 ตัว แล้วแบ่งตามเวลา 50% Train / 20% Validation / 30% Final Test
- **รอบหยาบ:** น้ำหนัก 5, 8, 11, …, 35% กับหุ้นสามตัว ให้ตัวที่สี่รับส่วนที่เหลือ (2,040 แบบต่อกลุ่ม)
  เก็บ Sharpe สูงสุดใน Train 5 อันดับต่อกลุ่ม (สูงสุด 75 พอร์ต)
- **Validation:** เก็บเฉพาะพอร์ตที่ Sharpe ไม่น้อยกว่าหุ้นชุดเดียวกันน้ำหนัก 25% ต่อตัว (Equal_4)
- **รอบละเอียด:** ขยาย ±2 จุดเปอร์เซ็นต์รอบน้ำหนักที่ผ่าน ทีละ 1 จุด จำกัด 5–35%
- **ล็อก 3 พอร์ต** ที่ Validation Sharpe สูงสุดและมาจากกลุ่มหุ้นต่างกัน บันทึกใน `sharpe_locked_portfolio.csv`
  ก่อนเปิด Final Test แต่ละพอร์ตทดสอบครั้งเดียวเทียบ Equal_4 ไม่ใช้ Test ย้อนกลับไปปรับ
- ทุกช่วงจำลอง buy and hold: เริ่มด้วยน้ำหนักที่กำหนด ถือหน่วยลงทุนคงที่ ไม่ rebalance
- Sharpe เป็น **รายวัน = mean / std (ddof=1)**, risk-free = 0%, ไม่ annualize

### ความเสถียรของ Sharpe (Validation เทียบ Final Test)

ตรวจหลังล็อกพอร์ตแล้ว **ไม่เปลี่ยนการเลือกพอร์ต** เพื่อไม่ให้ข้อมูล Final Test รั่วเข้าไปในการเลือก

```text
Sharpe_Stable = |Sharpe_Test - Sharpe_Validation| <= z × SE
SE = sqrt((1 + SR_val²/2) / n_val + (1 + SR_test²/2) / n_test)        (Lo 2002)
```

ค่าเริ่มต้น z = 2 (`--stability-z`) หรือกำหนดเกณฑ์ตายตัวด้วย `--max-sharpe-gap`
ผลอยู่ในคอลัมน์ `Validation_Sharpe`, `Sharpe_Gap`, `Sharpe_Gap_Limit`, `Sharpe_Stable` ของ `sharpe_final_summary.csv`

| ไฟล์ | รายละเอียด |
| --- | --- |
| `sharpe_splits.csv` | ช่วงวันที่และจำนวนวัน Train/Validation/Test |
| `sharpe_missing_returns.csv` | วันที่และหุ้นที่ไม่มีผลตอบแทน |
| `sharpe_train_validation.csv` | 5 อันดับ Train ต่อกลุ่ม พร้อมคะแนน Train/Validation/Benchmark |
| `sharpe_refined_validation.csv` | น้ำหนักรอบละเอียด คะแนนและสถานะผ่าน |
| `sharpe_locked_portfolio.csv` | 3 พอร์ตที่ล็อกก่อน Test พร้อม Validation_Rank |
| `sharpe_final_summary.csv` | 3 พอร์ตและ Equal_4 ของแต่ละพอร์ต พร้อมผลตรวจความเสถียร |
| `sharpe_final_daily.csv` | ผลตอบแทน มูลค่า และน้ำหนักปลายวัน |
| `reports/sharpe_final_test.png` | กราฟมูลค่าพอร์ตเทียบ Equal_4 ช่วง Final Test |
| `reports/sharpe_run.json` | จำนวนผู้สมัคร จำนวนผ่าน วิธีคำนวณ กฎความเสถียร และ hash ข้อมูลเข้า |

## 10. Monte Carlo VaR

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

- **normal:** ประมาณ mean vector และ covariance (ddof=1) แล้วสุ่มทุกหุ้นพร้อมกันผ่าน Cholesky
  จึงรักษา correlation ระหว่างหุ้น
- **bootstrap:** สุ่มทั้งแถว (ทุกหุ้นวันเดียวกัน) จากวันจริงแบบใส่คืน รักษา correlation และหางจริง
- horizon หลายวันสุ่มทีละวันแล้วบวก log return ข้ามวัน ไม่ได้คูณ √horizon
- VaR = `-quantile(log return สะสม, 1 - c)`, CVaR = ค่าลบของค่าเฉลี่ยผลลัพธ์ที่ ≤ quantile นั้น

| พอร์ต | ที่มา | การถือ |
| --- | --- | --- |
| `GridSearch_Top1` | แถวแรกของ `data/grid_search_top.csv` | ปรับน้ำหนักทุกวัน |
| `Sharpe_Rank1`–`Sharpe_Rank3` | `data/sharpe_locked_portfolio.csv` | buy and hold |
| `Equal_6` | หุ้นละ 1/6 | ปรับน้ำหนักทุกวัน |

**ข้อควรระวัง: in-sample** mean, covariance และวันที่ใช้ bootstrap มาจากข้อมูลทั้ง 5 ปี
ซึ่งรวมช่วงที่ใช้เลือกน้ำหนักพอร์ต ผลจึงมีแนวโน้มดูดีกว่าความจริง
แบบ normal ยังสมมติว่าแต่ละวันเป็นอิสระต่อกันและไม่มีหางหนา

## 11. Dashboard

`export_dashboard_data.py` สร้าง 24 scenario (ความเชื่อมั่น 95/99% × goal 4 แบบ × น้ำหนักสูงสุด 30/40/50%)
ค่าเริ่มต้นคือ `95_sharpe_40` ส่วน `portfolioEngine.ts` คำนวณแบบเดียวกันจาก `returnsData.ts`
(ตรวจแล้วว่าให้น้ำหนักตรงกันทุก scenario และตัวเลขต่างกันไม่เกิน 6e-7 จากการปัดทศนิยมใน JSON)

- overview ใช้ข้อมูลทั้งช่วง (in-sample) ส่วน backtest เป็น out-of-sample (30% หลัง)
- เกณฑ์ผ่าน backtest: Sharpe > 0.8, Max Drawdown < 15%, จำนวนวันขาดทุนเกิน VaR ไม่เกิน
  `ceil(expected + 2 × sqrt(n p (1-p)))` และผลตอบแทนไม่แพ้ Equal_6

## 12. ML Regime Detection (Phase 2)

โฟลเดอร์ `ml_regime/` แยกการวิเคราะห์สภาวะตลาด (Market Regime) ออกจาก Phase 1 โดยอ่านข้อมูลจาก `data/daily_returns.csv`, `data/sharpe_locked_portfolio.csv` และไฟล์ SPY/VIX ใน `feature/` แบบ read-only:

- ใช้ **Gaussian HMM** (เลือกจำนวน state ด้วย BIC จาก 2–4 state → ได้ 4 regime: สงบ, ปกติ, ระวัง, เครียด) เทียบกับ **K-Means**
- ช่วง test ใช้ **filtered probability** จาก Forward Algorithm ที่เขียนเอง เพื่อไม่ให้เกิด look-ahead bias
- ประเมินพฤติกรรมหุ้นรายตัว (Beta, Volatility, Pairwise Correlation) และทดสอบ Regime-conditional VaR ด้วย Kupiec POF test
- เอกสารฉบับเต็มอยู่ที่ [`ml_regime/README.md`](ml_regime/README.md) และคำอธิบายเชิงลึกสำหรับนำเสนออยู่ที่ [`ml_regime/ML_EXPLANATION.md`](ml_regime/ML_EXPLANATION.md)

## 13. ผลรันล่าสุด

ข้อมูล 2021-12-07 ถึง 2026-12-07 (1,255 วัน) รันวันที่ 2026-12-08

### VaR รายหุ้น 1 วัน (log %)

| หุ้น | Hist 95 | Param 95 | Hist 99 | Param 99 |
| --- | ---: | ---: | ---: | ---: |
| JNJ | 1.7209 | 1.8314 | 2.7357 | 2.6111 |
| DUK | 1.8125 | 1.8307 | 3.0004 | 2.6043 |
| KO | 1.5605 | 1.6827 | 2.5372 | 2.4032 |
| WM | 1.7722 | 1.9606 | 3.2265 | 2.7888 |
| WMT | 1.9861 | 2.2823 | 3.7005 | 3.2629 |
| KHC | 2.3612 | 2.4764 | 4.4776 | 3.5013 |

ที่ 99% Historical สูงกว่า Parametric ทุกตัว แสดงว่าหางจริงหนากว่าการแจกแจงปกติ

### Sharpe search (Train 627 / Validation 251 / Final Test 377 วัน)

| อันดับ | พอร์ต | Val Sharpe | Test Sharpe | ผลตอบแทน Test (พอร์ต / Equal_4) | เสถียร (±2SE = 0.163) |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | JNJ 5 / DUK 28 / KO 32 / WMT 35 | 0.098 | 0.083 | 33.64% / 42.85% | ผ่าน |
| 2 | DUK 7 / KO 31 / WM 27 / WMT 35 | 0.098 | 0.064 | 26.54% / 24.62% | ผ่าน |
| 3 | JNJ 7 / DUK 26 / WM 32 / WMT 35 | 0.097 | 0.058 | 23.44% / 33.98% | ผ่าน |

### Backtest VaR ของพอร์ตที่ล็อก (Final Test 2025-06-09 ถึง 2026-12-07, 377 วัน, buy and hold)

VaR คำนวณจาก 878 วันก่อน test (Train + Validation)

| พอร์ต | ผลตอบแทนรวม | ความผันผวนต่อปี | Sharpe (ต่อปี, rf 2%) | Max DD | VaR 95% | Breach 95% (คาด 18.85) | Breach 99% (คาด 3.77) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sharpe_Rank1 | 33.64% | 14.79% | 1.18 | -8.25% | 1.42% | 20 | 2 |
| Equal_4_Rank1 | 42.85% | 14.20% | 1.54 | -8.01% | 1.29% | 19 | 2 |
| Sharpe_Rank2 | 26.54% | 15.58% | 0.88 | -9.41% | 1.35% | 23 | 2 |
| Equal_4_Rank2 | 24.62% | 14.31% | 0.89 | -9.36% | 1.35% | 14 | 2 |
| Sharpe_Rank3 | 23.44% | 15.36% | 0.79 | -13.73% | 1.38% | 24 | 3 |
| Equal_4_Rank3 | 33.98% | 14.60% | 1.20 | -9.98% | 1.33% | 18 | 2 |
| Equal_6 | 30.53% | 13.97% | 1.13 | -8.87% | 1.25% | 19 | 1 |
| SPY (ถึง 2026-12-04, price return) | 21.52% | 13.87% | 0.80 | -11.46% | 1.79% | 8 | 2 |

จำนวน breach ของ VaR 99% ทุกพอร์ตไม่เกินค่าที่คาด ส่วน VaR 95% ของ Rank2 และ Rank3 เกินค่าที่คาด (23 และ 24 จาก 18.85)
แต่ยังไม่เกินเกณฑ์ `ceil(18.85 + 2 × sqrt(377 × 0.05 × 0.95)) = 28` ที่ใช้ใน Dashboard

### Monte Carlo VaR 1 วัน (log %, 10,000 รอบ, seed 42)

| พอร์ต | Hist 95 | Param 95 | MC normal 95 | MC bootstrap 95 | Hist 99 | Param 99 | MC normal 99 | MC bootstrap 99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GridSearch_Top1 | 1.4292 | 1.5131 | 1.5444 | 1.4281 | 2.4865 | 2.1664 | 2.2193 | 2.4893 |
| Sharpe_Rank1 | 1.4006 | 1.4489 | 1.4493 | 1.3697 | 2.2445 | 2.0756 | 2.1013 | 2.1864 |
| Sharpe_Rank2 | 1.3724 | 1.4747 | 1.4938 | 1.3622 | 2.4459 | 2.1120 | 2.1792 | 2.4364 |
| Sharpe_Rank3 | 1.3975 | 1.4861 | 1.5249 | 1.4030 | 2.4684 | 2.1261 | 2.1589 | 2.5726 |
| Equal_6 | 1.2482 | 1.3610 | 1.3668 | 1.2535 | 2.0792 | 1.9449 | 1.9407 | 2.0935 |

VaR 21 วัน (เงินลงทุน 100,000 บาท)

| พอร์ต | normal 95% | normal 99% | bootstrap 95% | bootstrap 99% |
| --- | ---: | ---: | ---: | ---: |
| GridSearch_Top1 | 5.6878% (5,529) | 8.5760% (8,219) | 6.1034% (5,921) | 9.3591% (8,935) |
| Sharpe_Rank1 | 5.3698% (5,228) | 8.1346% (7,813) | 5.7385% (5,577) | 8.7281% (8,358) |
| Sharpe_Rank2 | 5.5623% (5,410) | 8.3264% (7,989) | 5.9289% (5,757) | 9.1009% (8,699) |
| Sharpe_Rank3 | 5.6710% (5,513) | 8.5120% (8,160) | 6.0660% (5,886) | 8.9425% (8,554) |
| Equal_6 | 5.3009% (5,163) | 7.6932% (7,405) | 5.6745% (5,516) | 8.3041% (7,969) |

### อ่านผล

- พอร์ตที่เลือกทุกวิธีมี Sharpe ใกล้กันระหว่างช่วงเวลา (ข้อมูล 5 ปีทำให้ค่าประมาณนิ่งขึ้น)
  แต่ส่วนใหญ่ยังแพ้พอร์ตถือเท่ากันในช่วง Test มีเพียง Sharpe_Rank2 ที่ชนะ Equal_4 เล็กน้อย
- Equal_6 มี VaR ต่ำที่สุดทุกวิธี เพราะกระจายความเสี่ยงครบ 6 ตัว
- MC bootstrap ระยะ 21 วันสูงกว่า normal ทุกพอร์ต สอดคล้องกับหางจริงที่หนากว่าการแจกแจงปกติ
