# ML Regime Detection (Phase 2)

แบ่งสภาวะตลาด (regime) จาก SPY + VIX ด้วย Gaussian HMM (เทียบ K-Means) แล้วดูว่าหุ้น 6 ตัวและพอร์ตมีพฤติกรรม/ความเสี่ยงต่างกันอย่างไรในแต่ละ regime

โฟลเดอร์นี้ **อ่านไฟล์โปรเจกต์หลักอย่างเดียว** (ไม่แก้ ไม่ import โค้ดจาก `src/`) และเขียน output ลงใน `ml_regime/` เท่านั้น

## วิธีรัน

จากโฟลเดอร์ `ml_regime` (ใช้ `.venv` ที่ root ของ repo):

```powershell
..\.venv\Scripts\python.exe -m pip install -r requirements.txt   # ครั้งแรกครั้งเดียว
..\.venv\Scripts\python.exe code\data_check.py                  # 0) ตรวจ input
..\.venv\Scripts\python.exe code\regime_detection.py            # 1) HMM + K-Means
..\.venv\Scripts\python.exe code\regime_portfolio_analysis.py   # 2) หุ้น/พอร์ต/VaR ตาม regime
```

seed ล็อกไว้ทั้งหมด (`config.SEED`, HMM ลอง seed 0–9 เลือก log-likelihood สูงสุด) รันซ้ำได้ไฟล์ผลเหมือนเดิมทุกไบต์

## โครงสร้าง

| ไฟล์ | หน้าที่ |
|---|---|
| `config.py` | path ของ input, ช่วง train/test, จำนวน state, seed, ชื่อ/สี regime |
| `code/common.py` | อ่านไฟล์ Investing.com, ปฏิทินตลาด NYSE, ผลตอบแทนพอร์ต, VaR |
| `code/data_check.py` | ตรวจคอลัมน์ วันที่ ค่าว่าง รูปแบบตัวเลข วันหยุด → `reports/tables/data_check.csv` |
| `code/regime_detection.py` | สร้าง feature, เลือกจำนวน state ด้วย BIC, ติด label regime → `data/`, ตาราง, รูป timeline |
| `code/regime_portfolio_analysis.py` | beta/vol/corr ของหุ้นตาม regime, VaR backtest แบบปกติ vs ตาม regime |

### Input (อ่านอย่างเดียว)

- `../data/daily_returns.csv` – log return 6 หุ้น (yfinance Adj Close)
- `../feature/*SPY*.csv`, `../feature/*Volatility*.csv` – ราคา SPY และ VIX จาก Investing.com
- `../data/sharpe_locked_portfolio.csv` – น้ำหนัก Sharpe_Rank1
- `../feature/ml_features_6stocks.csv` – ตรวจเท่านั้น **ไม่ใช้คอลัมน์ `y_*` (target) ใน regime**

## วิธีการ

1. **Feature (3 ตัว, ของตลาดเท่านั้น):** SPY log return รายวัน, SPY volatility 21 วัน (annualized), ระดับ VIX
2. **Split:** train 2021-12-07 → 2025-02-14 (801 วัน), test 2025-02-18 → 2026-12-04 (453 วัน) ให้เหตุการณ์ภาษีเม.ย. 2025 อยู่ใน test
3. **Scaler / HMM / K-Means fit บน train เท่านั้น**
4. **เลือกจำนวน state ด้วย BIC** (2, 3, 4) และต้องไม่มี regime ไหนเล็กกว่า 5% ของ train
5. **ไม่มี look-ahead:** label ใน test ใช้ *filtered probability* จาก forward algorithm ที่เขียนเอง (ใช้ข้อมูลถึงวัน t เท่านั้น) ตรวจแล้วว่าตรงกับ `model.score` และ `predict_proba` ของ hmmlearn ส่วน Viterbi (smoothed) ใช้กับ train เท่านั้นและตั้งชื่อคอลัมน์ว่า `_smoothed_train_only`
6. **เรียงชื่อ regime ตามความผันผวน:** สงบ → ปกติ → ระวัง → เครียด
7. **VaR ตาม regime:** ใช้ regime ของวัน **t−1** เลือกวัน train ที่ regime เดียวกันมาคิด historical VaR (ถ้าน้อยกว่า 30 วันใช้ VaR ปกติแทน) แล้วนับ breach + Kupiec test เทียบ VaR ปกติ

## ผลลัพธ์

### จำนวน regime (BIC ต่ำ = ดี)

| state | BIC | |
|---|---|---|
| 2 | 4,605.9 | |
| 3 | 4,043.3 | |
| **4** | **3,612.8** | เลือก (regime เล็กสุด 19%) |

| regime | SPY vol | VIX เฉลี่ย | อยู่นานเฉลี่ย |
|---|---|---|---|
| สงบ (Calm) | 10.4% | 13.4 | 37 วัน |
| ปกติ (Normal) | 12.7% | 17.1 | 29 วัน |
| ระวัง (Elevated) | 18.3% | 21.2 | 30 วัน |
| เครียด (Stress) | 27.0% | 27.7 | 39 วัน |

ค่าทแยงของ transition matrix ≈ 0.97 → regime คงตัว ไม่สลับไปมารายวัน

### ช่วงเวลาของแต่ละ regime (HMM filtered, เฉพาะช่วงที่ยาว ≥ 10 วันซื้อขาย)

ตารางเต็มทุกช่วง (รวมช่วงสั้น 1–9 วัน และของ K-Means) อยู่ที่ `reports/tables/regime_periods.csv` ส่วนตารางนี้คือ `regime_periods_hmm_main.csv`

| regime | เริ่ม | จบ | วันซื้อขาย | ช่วง | SPY เปลี่ยน | VIX สูงสุด |
|---|---|---|---|---|---|---|
| ระวัง | 2021-12-07 | 2022-02-11 | 47 | train | −5.9% | 32.0 |
| **เครียด** | **2022-02-14** | **2022-03-29** | **31** | train | +5.1% | 36.4 |
| ระวัง | 2022-03-30 | 2022-04-25 | 18 | train | −6.6% | 28.2 |
| **เครียด** | **2022-04-26** | **2022-07-20** | **59** | train | −5.1% | 34.8 |
| ระวัง | 2022-07-21 | 2022-09-12 | 37 | train | +3.0% | 26.9 |
| **เครียด** | **2022-09-13** | **2022-12-12** | **64** | train | +1.5% | 33.6 |
| ระวัง | 2022-12-13 | 2023-04-13 | 83 | train | +2.9% | 26.5 |
| ปกติ | 2023-04-14 | 2023-06-05 | 36 | train | +3.6% | 20.1 |
| สงบ | 2023-06-06 | 2023-08-01 | 39 | train | +6.6% | 15.4 |
| ปกติ | 2023-08-02 | 2023-08-30 | 21 | train | +0.2% | 17.9 |
| สงบ | 2023-08-31 | 2023-09-20 | 14 | train | −2.6% | 15.1 |
| ปกติ | 2023-09-21 | 2023-11-22 | 45 | train | +5.5% | 21.7 |
| สงบ | 2023-11-24 | 2024-02-21 | 60 | train | +9.2% | 15.8 |
| สงบ | 2024-02-26 | 2024-04-03 | 27 | train | +2.6% | 15.2 |
| ปกติ | 2024-04-04 | 2024-05-08 | 25 | train | +0.8% | 19.2 |
| สงบ | 2024-05-09 | 2024-07-18 | 48 | train | +6.2% | 15.9 |
| ปกติ | 2024-07-19 | 2024-08-01 | 10 | train | −1.1% | 18.6 |
| ระวัง | 2024-08-09 | 2024-09-11 | 23 | train | +4.0% | 22.4 |
| ปกติ | 2024-09-12 | 2024-11-13 | 45 | train | +6.8% | 23.2 |
| สงบ | 2024-11-29 | 2024-12-16 | 12 | train | +0.7% | 14.7 |
| ปกติ | 2024-12-20 | 2025-03-03 | 47 | train→test | −1.2% | 22.8 |
| ระวัง | 2025-03-04 | 2025-04-02 | 22 | test | −2.1% | 27.9 |
| **เครียด** | **2025-04-03** | **2025-05-12** | **27** | test | +8.6% | 52.3 |
| ระวัง | 2025-05-13 | 2025-06-06 | 18 | test | +2.1% | 22.3 |
| ปกติ | 2025-06-09 | 2025-08-13 | 46 | test | +7.5% | 21.6 |
| ปกติ | 2025-09-15 | 2025-10-15 | 23 | test | +0.6% | 21.7 |
| ปกติ | 2025-10-17 | 2025-11-17 | 22 | test | +0.2% | 22.4 |
| ปกติ | 2025-11-26 | 2025-12-22 | 18 | test | +0.8% | 17.6 |
| สงบ | 2025-12-23 | 2026-01-12 | 13 | test | +1.0% | 15.4 |
| ปกติ | 2026-01-13 | 2026-03-05 | 36 | test | −1.8% | 23.8 |
| ระวัง | 2026-03-06 | 2026-04-28 | 37 | test | +5.8% | 31.0 |
| ปกติ | 2026-04-29 | 2026-06-24 | 39 | test | +3.0% | 22.2 |
| ปกติ | 2026-07-09 | 2026-08-27 | 36 | test | +2.6% | 20.7 |
| ปกติ | 2026-09-24 | 2026-11-04 | 30 | test | −0.0% | 21.2 |
| **เครียด** | **2026-11-18** | **2026-12-04** | **12** | test | −0.3% | 35.9 |

ช่องว่างระหว่างแถว = ช่วงสั้นที่สลับไปมา (< 10 วัน) ดูได้ในตารางเต็ม
หมายเหตุ: "SPY เปลี่ยน" วัดจากวันแรกถึงวันสุดท้ายของช่วง ช่วงเครียดเม.ย. 2025 จึงเป็น +8.6% เพราะ HMM เข้าสถานะเครียดหลังตลาดร่วงไปแล้ว (2025-04-03) แล้วตลาดเด้งกลับระหว่างช่วง ความหมายของ "เครียด" คือ **ความผันผวนสูง** ไม่ใช่ "ราคาลง"

### Sanity check

- **ปี 2022 (ตลาดหมี):** HMM ให้ เครียด 61% + ระวัง 39% ของวัน; K-Means ให้ เครียด 52%
- **เม.ย. 2025 (test, ไม่เคยเห็นตอน fit):** ทั้ง HMM และ K-Means ขึ้น เครียด วันที่ 2025-04-03 พอดี HMM คงสถานะเครียดต่อเนื่อง ส่วน K-Means สลับ เครียด/ปกติ ไปมา (เช่น 9–15 เม.ย.)

### หุ้นในแต่ละ regime (`stock_by_regime.csv`, `correlation_by_regime.csv`)

- Beta vs SPY ตอนเครียดยังต่ำทุกตัว: JNJ 0.24, DUK 0.28, KHC 0.29, KO 0.37, WM 0.38, WMT 0.46 → เป็นหุ้นป้องกันจริง
- แต่ **correlation เฉลี่ยระหว่างหุ้นเพิ่มขึ้นตอนเครียด**: 0.32 (สงบ) → 0.30 → 0.39 → **0.52 (เครียด)** → ประโยชน์การกระจายความเสี่ยงลดลงตอนที่ต้องการมากที่สุด
- Volatility ของทุกหุ้นสูงสุดใน regime เครียด

### VaR backtest ช่วง test (453 วัน; คาด breach 22.65 ที่ 95%, 4.53 ที่ 99%)

| พอร์ต | วิธี | breach 95% (p Kupiec) | breach 99% (p Kupiec) |
|---|---|---|---|
| Equal_6 | VaR ปกติ | 28 (0.265) | 2 (0.179) |
| Equal_6 | VaR ตาม regime | 32 (0.057) | 10 (0.026) |
| Sharpe_Rank1 | VaR ปกติ | 32 (0.057) | 4 (0.798) |
| Sharpe_Rank1 | VaR ตาม regime | 33 (0.036) | 4 (0.798) |

**ข้อสรุปตรงไปตรงมา:** VaR ตาม regime **ไม่ได้ลดจำนวน breach** โดยรวม (ในวัน "ปกติ" ช่วง test ตลาดผันผวนกว่าวัน "ปกติ" ช่วง train ทำให้ VaR ระดับปกติต่ำเกินไป)

**แต่ regime ใช้เป็นสัญญาณเตือนได้:** หลังวันที่เป็น เครียด (38 วันใน test) VaR 95% ปกติโดน breach Equal_6 **8 ครั้ง** (คาด 1.9, p = 0.001) และ Sharpe_Rank1 **7 ครั้ง** (p = 0.003) → VaR ค่าเดียวประเมินความเสี่ยงต่ำเกินไปในช่วงเครียดอย่างมีนัยสำคัญ

## ไฟล์ output

- `data/market_features.csv`, `data/regimes.csv` (label K-Means, HMM filtered, ความน่าจะเป็นแต่ละ regime, Viterbi เฉพาะ train)
- `reports/tables/`: `data_check`, `hmm_bic`, `hmm_transition_matrix`, `hmm_state_means`, `regime_stats`, `regime_periods`, `regime_periods_hmm_main`, `regime_switches`, `sanity_check`, `stock_by_regime`, `correlation_by_regime`, `var_breaches_by_regime`, `var_regime_conditional`
- `reports/figures/`: `regime_timeline.png`, `hmm_filtered_probabilities.png`, `stock_beta_vol_by_regime.png`, `var_backtest_by_regime.png`

## ข้อจำกัด / ความต่างจากส่วนอื่นของ repo

- **Split ไม่ตรงกับ grid search หลัก** (repo ใช้ Final Test เริ่ม 2025-06-09) ที่นี่เริ่ม 2025-02-18 เพื่อให้เม.ย. 2025 อยู่ใน test
- **น้ำหนัก Sharpe_Rank1** (JNJ 5 / DUK 28 / KO 32 / WMT 35) มาจาก `sharpe_locked_portfolio.csv` ซึ่งเลือกด้วยข้อมูลถึง 2025-06-06 → ทับกับช่วง test ของที่นี่ ~4 เดือน (ผลของ Sharpe_Rank1 จึงไม่ out-of-sample เต็มที่; Equal_6 ไม่มีปัญหานี้) เปลี่ยนน้ำหนักได้ที่ `config.SHARPE_WEIGHTS_PCT`
- ข้อมูลร่วมกันมี 1,254 วัน (2021-12-07 → 2026-12-04) ตาม `daily_returns.csv`
- SPY จาก Investing.com ไม่รวมปันผล (กระทบ return เล็กน้อยวัน ex-dividend)
- train มีวัฏจักรตลาดแค่ ~3 ปี; regime "เครียด" ใน train ส่วนใหญ่มาจากปี 2022 เหตุการณ์เดียว
- Gaussian HMM สมมติว่า feature ในแต่ละ regime แจกแจงปกติ (return จริงหางหนา)

## คำอธิบายการทำงานของ ML แบบละเอียด

ย้ายไปไฟล์แยก: [ML_EXPLANATION.md](ML_EXPLANATION.md) (pipeline, parameter, feature, การทำงานของโมเดล, ตัวอย่าง 3–4 เม.ย. 2025, วิธีอ่านผล, คำถามที่อาจารย์น่าจะถาม)
