# 📘 ML Regime Detection อธิบายแบบเข้าใจง่าย

> วิธีรันและตารางผลเต็มอยู่ใน [README.md](README.md)
> เปิดไฟล์นี้ด้วย **Ctrl+Shift+V** จะเห็นรูปและกดเปิด "▶ ดูรายละเอียด" ได้

---

## ⏱️ สรุปใน 1 นาที

| | |
|---|---|
| 🎯 **ทำอะไร** | ให้ ML แบ่งตลาดเป็น 4 "สภาวะ" (regime) จาก SPY + VIX แล้วดูว่าความเสี่ยงของพอร์ตเปลี่ยนไปตามสภาวะไหม |
| 🤖 **โมเดล** | **Gaussian HMM** (ตัวหลัก) เทียบกับ **K-Means** (ตัวเทียบขั้นต่ำ) |
| 📊 **ใช้ข้อมูล** | 3 ตัว: ผลตอบแทน SPY, ความผันผวน SPY 21 วัน, VIX |
| 📅 **แบ่งข้อมูล** | train 7 ธ.ค. 2021 – 14 ก.พ. 2025 (801 วัน) · test 18 ก.พ. 2025 – 4 ธ.ค. 2026 (453 วัน) |
| ✅ **ผลดี** | จับวิกฤตภาษีได้ **วันแรก** (3 เม.ย. 2025) ทั้งที่โมเดลไม่เคยเห็นข้อมูลช่วงนั้น |
| ⚠️ **ผลที่ต้องพูดตรง ๆ** | VaR ที่ปรับตาม regime **ไม่ได้ลด** จำนวนวันขาดทุนเกิน VaR แต่ regime ใช้ **เตือนภัย** ได้: หลังวันเครียด VaR ปกติพลาด 8 ครั้ง จากที่ควรพลาดแค่ 1.9 |

**4 regime ที่ได้** (ตั้งชื่อตามระดับความผันผวน ไม่ใช่ทิศทางราคา)

| | regime | SPY ผันผวน/ปี | VIX เฉลี่ย | อยู่นานเฉลี่ย |
|---|---|---|---|---|
| 🟢 | **สงบ** (Calm) | 10% | 13 | 37 วัน |
| 🟡 | **ปกติ** (Normal) | 13% | 17 | 29 วัน |
| 🟠 | **ระวัง** (Elevated) | 18% | 21 | 30 วัน |
| 🔴 | **เครียด** (Stress) | 27% | 28 | 39 วัน |

![regime timeline](reports/figures/regime_timeline.png)
*รูปบน = K-Means สีสลับไปมาทุกวัน · รูปล่าง = HMM สีเป็นช่วงยาวต่อเนื่อง · เส้นประ = จุดเริ่ม test*

> ❗ **สิ่งที่ยังไม่มีในโปรเจกต์:** ยังไม่มีโมเดลทำนายความเสี่ยง (risk prediction model) ที่ train แล้ว ไฟล์ 35 features (`ml_features_6stocks.csv`) ยังไม่ถูกใช้กับโมเดลใด และไม่มี LSTM ในโค้ด

---

## 📑 สารบัญ

1. [ภาพรวม: ข้อมูลไหลอย่างไร](#1-ภาพรวม-ข้อมูลไหลอย่างไร)
2. [Parameter ที่ตั้งไว้](#2-parameter-ที่ตั้งไว้)
3. [Feature (ข้อมูลที่ป้อนให้โมเดล)](#3-feature-ข้อมูลที่ป้อนให้โมเดล)
4. [โมเดลทำงานอย่างไร ทีละขั้น](#4-โมเดลทำงานอย่างไร-ทีละขั้น)
5. [ตัวอย่างจริง: วันที่ 3–4 เม.ย. 2025](#5-ตัวอย่างจริง-วันที่-34-เมย-2025)
6. [วิธีอ่านกราฟและตาราง](#6-วิธีอ่านกราฟและตาราง)
7. [คำถามที่อาจารย์น่าจะถาม](#7-คำถามที่อาจารย์น่าจะถาม)

---

## 1. ภาพรวม: ข้อมูลไหลอย่างไร

> **ใจความ:** มี 3 สคริปต์ รันตามลำดับ แต่ละตัวใช้ผลของตัวก่อนหน้า

```
 📂 ราคา SPY, VIX, ผลตอบแทนหุ้น 6 ตัว
          │
          ▼
 ① data_check.py ............ ตรวจว่าข้อมูลครบ ถูกรูปแบบ (ไม่แก้ข้อมูล)
          │
          ▼
 ② regime_detection.py ...... สร้าง feature → สอน K-Means และ HMM → ติดป้าย regime ทุกวัน
          │                     📄 regimes.csv  🖼️ regime_timeline.png
          ▼
 ③ regime_portfolio_analysis.py
                              หุ้นแต่ละตัวทำตัวอย่างไรในแต่ละ regime
                              VaR ปกติ vs VaR ตาม regime → นับวันที่ขาดทุนเกิน
                              🖼️ stock_beta_vol_by_regime.png  🖼️ var_backtest_by_regime.png
```

<details>
<summary>▶ ดูรายละเอียด: แผนภาพเต็มพร้อมเลขบรรทัดในโค้ด</summary>

ตัวย่อ: **cfg** = [config.py](config.py) · **cm** = [code/common.py](code/common.py) · **dc** = [code/data_check.py](code/data_check.py) · **rd** = [code/regime_detection.py](code/regime_detection.py) · **rpa** = [code/regime_portfolio_analysis.py](code/regime_portfolio_analysis.py) · **fv2** = [../feature/features_v2.py](../feature/features_v2.py)

```
 INPUT (อ่านอย่างเดียว อยู่นอก ml_regime)
 ─────────────────────────────────────────
 feature/ราคาย้อนหลัง กองทุนอีทีเอฟ SPY.csv           ┐
 feature/ข้อมูลย้อนหลังของ ดัชนี CBOE Volatility ...csv ├─► [0] data_check.py  (ตรวจอย่างเดียว)
 data/daily_returns.csv (log return หุ้น 6 ตัว)        │        └─► reports/tables/data_check.csv
 feature/ml_features_6stocks.csv (อ่านแค่หัวคอลัมน์)    ┘
                 │
                 ▼
 [1] regime_detection.py
     a) ราคาปิด SPY, VIX → ตัดวันตลาดปิด → spy_ret, spy_vol21, vix → ป้าย train/test  (rd:29-48)
     b) Standardize ด้วย mean/std ของ train                                          (rd:264-265)
     c) K-Means k=3 fit บน train → kmeans_regime                                     (rd:270-274)
     d) HMM 2/3/4 state × 10 seed fit บน train → BIC → เลือกจำนวน state             (rd:277-307)
     e) Forward filter ทุกวัน → p_สงบ..p_เครียด, hmm_regime                          (rd:314-322)
     f) Viterbi เฉพาะ train → hmm_regime_smoothed_train_only                         (rd:323-325)
        ├─► data/market_features.csv, data/regimes.csv
        ├─► tables: hmm_bic, hmm_transition_matrix, hmm_state_means, regime_stats,
        │           regime_switches, sanity_check, regime_periods, regime_periods_hmm_main
        └─► figures: regime_timeline.png, hmm_filtered_probabilities.png
                 │
                 ▼
 [2] regime_portfolio_analysis.py   (+ daily_returns.csv, sharpe_locked_portfolio.csv)
     a) หุ้น × regime: vol, beta, corr                                               (rpa:40-63)
        └─► stock_by_regime.csv, correlation_by_regime.csv, stock_beta_vol_by_regime.png
     b) พอร์ต Equal_6, Sharpe_Rank1 → VaR จาก train → นับ breach ใน test + Kupiec   (rpa:68-116)
        └─► var_breaches_by_regime.csv, var_regime_conditional.csv, var_backtest_by_regime.png

 แยกต่างหาก (ไม่เชื่อมกับข้างบน)
 feature/ ไฟล์ Investing.com 13 ไฟล์ ─► features_v2.py ─► ml_features_6stocks.csv
                                       (35 features + 3 targets y_*) ─► ยังไม่มีโมเดลใช้
```

</details>

---

## 2. Parameter ที่ตั้งไว้

> **ใจความ:** ค่าที่ตั้งเองทั้งหมดอยู่ใน `config.py` ไฟล์เดียว ตัวที่สำคัญที่สุดมี 6 ตัว

| ⚙️ ค่า | ตั้งไว้ | ทำไม |
|---|---|---|
| วันแบ่ง train / test | 14 ก.พ. / 18 ก.พ. 2025 | ให้วิกฤตเม.ย. 2025 อยู่ใน test เพื่อทดสอบกับเหตุการณ์ที่โมเดลไม่เคยเห็น |
| ช่วงคิดความผันผวน | 21 วัน | ≈ 1 เดือน ใกล้กรอบ 30 วันของ VIX |
| จำนวน regime ที่ลอง | 2, 3, 4 | ตีความทางการเงินได้ ให้ BIC เป็นตัวเลือก |
| จำนวนรอบเริ่มใหม่ของ HMM | 10 seed | HMM ไวต่อจุดเริ่มต้น ลองหลายครั้งแล้วเลือกที่ดีที่สุด |
| regime ต้องมีวันอย่างน้อย | 5% ของ train | กัน regime ที่มีวันน้อยเกินจนประมาณค่าไม่ได้ |
| ระดับ VaR | 95% และ 99% | มาตรฐานที่ใช้ทั่วไปและตรงกับส่วนอื่นของโปรเจกต์ |

<details>
<summary>▶ ดูรายละเอียด: parameter ทุกตัว พร้อมเลขบรรทัด และผลถ้าเปลี่ยนค่า</summary>

**ใน config.py**

| ชื่อ | ค่า | ใช้ที่ | หน้าที่ | ถ้าเปลี่ยนค่า | ทำไมเลือกค่านี้ |
|---|---|---|---|---|---|
| `TRAIN_END` / `TEST_START` | 2025-02-14 / 2025-02-18 | [cfg:29-30](config.py#L29), [cm:66-70](code/common.py#L66), [dc:97-104](code/data_check.py#L97) | แบ่งตามเวลา (ไม่สุ่ม) train 801 วัน test 453 วัน | ถ้าเลื่อน test ไปหลัง 2025-04-03 วิกฤตจะไปอยู่ใน train · มีวันตกระหว่างสองค่า data_check จะหยุด ([dc:103-104](code/data_check.py#L103)) | ตามที่กลุ่มกำหนด (15–17 ก.พ. เป็นเสาร์ อาทิตย์ และ Presidents' Day) **ต่างจาก grid search หลักที่ test เริ่ม 2025-06-09** ([cfg:27](config.py#L27)) |
| `VOL_WINDOW` | 21 | [cfg:33](config.py#L33), [rd:41](code/regime_detection.py#L41) | หน้าต่าง rolling std ของ SPY | สั้นลง: ไวขึ้นแต่สลับบ่อย · ยาวขึ้น: นิ่งแต่ช้า | ≈ 1 เดือน |
| `TRADING_DAYS` | 252 | [cfg:34](config.py#L34), [rd:41](code/regime_detection.py#L41), [rpa:52-53](code/regime_portfolio_analysis.py#L52) | แปลงเป็นต่อปี | ไม่กระทบ regime (standardize ตัดหน่วยออก) | มาตรฐาน |
| `SEED` | 42 | [cfg:37](config.py#L37), [rd:270](code/regime_detection.py#L270) | random_state ของ K-Means | มี n_init=10 ช่วย ผลมักเหมือนเดิม (ไม่ได้ทดสอบ) | ล็อกให้รันซ้ำได้ |
| `KMEANS_K` | 3 | [cfg:38](config.py#L38), [rd:270-272](code/regime_detection.py#L270) | จำนวนกลุ่ม K-Means | baseline เปลี่ยน | baseline ง่าย ๆ **ไม่ได้เลือกด้วย BIC** |
| `HMM_STATES` | (2,3,4) | [cfg:39](config.py#L39), [rd:278](code/regime_detection.py#L278) | จำนวน regime ที่ลอง | เพิ่ม 5–6 BIC อาจลดอีก (**ไม่ได้ลอง**) | ตีความได้ |
| `HMM_SEEDS` | 10 seed | [cfg:40](config.py#L40), [rd:89-100](code/regime_detection.py#L89) | ลองจุดเริ่ม 10 แบบ เลือก log-likelihood สูงสุด | น้อยลง: เสี่ยง local optimum | seed ที่ดีที่สุดคือ 6, 1, 8 สำหรับ 2/3/4 state จุดเริ่มมีผลจริง |
| `HMM_N_ITER` | 200 | [cfg:41](config.py#L41), [rd:91](code/regime_detection.py#L91) | รอบสูงสุดของ EM | น้อยเกินอาจไม่ลู่เข้า | ทุกขนาด converged=True |
| `HMM_COVARIANCE` | "full" | [cfg:42](config.py#L42), [rd:90](code/regime_detection.py#L90), [rd:58](code/regime_detection.py#L58) | covariance เต็ม 3×3 | "diag" จะถือว่า vol กับ VIX ไม่สัมพันธ์กัน | vol กับ VIX ไปด้วยกันมาก |
| ค่าอื่นของ HMM | default | [rd:90-91](code/regime_detection.py#L90) | tol, min_covar | – | โค้ดไม่ได้กำหนด |
| `MIN_REGIME_SHARE` | 0.05 | [cfg:43](config.py#L43), [rd:290](code/regime_detection.py#L290), [rd:294-304](code/regime_detection.py#L294) | ทุก regime ≥ 5% ของ train ไม่ผ่านจะถอยไปจำนวนน้อยกว่า | ถ้าตั้ง 20% แบบ 4 state (เล็กสุด 18.98%) จะไม่ผ่าน | 5% ≈ 40 วัน (เกณฑ์ตั้งเอง) |
| `MIN_PERIOD_DAYS` | 10 | [cfg:44](config.py#L44), [rd:391](code/regime_detection.py#L391) | คัดช่วงหลักในรายงาน | ไม่กระทบโมเดล | ใช้แสดงผล |
| `REGIME_NAMES` | สงบ…เครียด | [cfg:47-51](config.py#L47) | ชื่อเรียงตามความผันผวน | – | ดูข้อ 4.5 |
| `SANITY_YEAR` | 2022 | [cfg:56](config.py#L56), [rd:362-368](code/regime_detection.py#L362) | ปี 2022 ต้องไม่ถูกเรียกว่าสงบ (สงบ < 50%) | – | ปีตลาดหมีที่รู้กันทั่วไป |
| `STRESS_EVENT_START` | 2025-04-03 | [cfg:57](config.py#L57), [rd:369-381](code/regime_detection.py#L369) | ต้องจับได้ภายใน 5 วัน | – | วันแรกที่ร่วงแรงหลังประกาศภาษี |
| `CONFIDENCES` | 0.95, 0.99 | [cfg:60](config.py#L60), [rpa:76](code/regime_portfolio_analysis.py#L76) | ระดับ VaR | 99% คาด breach แค่ 4.5 ครั้ง ทดสอบได้ไม่แม่น | มาตรฐาน |
| `SHARPE_WEIGHTS_PCT` / `SHARPE_RANK` | None / 1 | [cfg:63-64](config.py#L63), [cm:93-105](code/common.py#L93) | น้ำหนักพอร์ต Sharpe | ได้พอร์ตอื่น | ใช้พอร์ตที่ repo ล็อกไว้ |
| `MIN_DAYS_WARNING` | 60 | [cfg:65](config.py#L65), [rpa:32-35](code/regime_portfolio_analysis.py#L32) | เตือนเมื่อวันน้อยกว่า 60 หรือ breach ที่คาดน้อยกว่า 5 | – | ตัวอย่างเล็กเชื่อถือได้น้อย |

**ค่าที่ฝังในโค้ด**

| ชื่อ | ค่า | ใช้ที่ | หน้าที่ |
|---|---|---|---|
| `FEATURES` | spy_ret, spy_vol21, vix | [rd:24](code/regime_detection.py#L24) | feature 3 ตัว |
| `n_init` K-Means | 10 | [rd:270](code/regime_detection.py#L270) | รัน 10 รอบ เลือกที่กลุ่มแน่นที่สุด |
| ตัวที่ใช้เรียงชื่อ regime | spy_vol21 | [rd:267](code/regime_detection.py#L267), [rd:282](code/regime_detection.py#L282) | vol สูงกว่า = ชื่อเครียดกว่า |
| `allow_singular` | True | [rd:70](code/regime_detection.py#L70) | กันโปรแกรมพัง |
| quantile | linear | [cm:90](code/common.py#L90) | เหมือนส่วนอื่นของโปรเจกต์ |
| วันขั้นต่ำของ VaR ตาม regime | 30 | [rpa:86](code/regime_portfolio_analysis.py#L86) | น้อยกว่านี้ใช้ VaR ปกติแทน (ไม่เกิดจริง ทุก regime มี 158–230 วัน) |
| Kupiec | α 0.05, df 1 | [rpa:29](code/regime_portfolio_analysis.py#L29), [rpa:106](code/regime_portfolio_analysis.py#L106) | p < 0.05 = ไม่ผ่าน |
| sanity เม.ย. 2025 | lag ≤ 5 วัน, หา peak ย้อน 90 วัน | [rd:371](code/regime_detection.py#L371), [rd:381](code/regime_detection.py#L381) | |
| ค่าผิดปกติ | abs(return) > 25% | [dc:74](code/data_check.py#L74) | จับกรณีข้อมูลเป็น % |

</details>

---

## 3. Feature (ข้อมูลที่ป้อนให้โมเดล)

> **ใจความ:** โมเดล regime ดูแค่ 3 ตัวเลขต่อวัน ทุกตัวรู้ค่าได้ ณ สิ้นวันนั้น ไม่มีข้อมูลอนาคต

| | feature | คืออะไร | ภาษาคน |
|---|---|---|---|
| 📈 | `spy_ret` | log return ของ SPY วันนี้ | วันนี้ตลาดขึ้นหรือลงแค่ไหน |
| 🌊 | `spy_vol21` | ความผันผวนจริง 21 วันล่าสุด (ต่อปี) | เดือนที่ผ่านมาตลาดแกว่งแค่ไหน (มองย้อนหลัง) |
| 😨 | `vix` | ดัชนี VIX | ตลาดกลัวว่าเดือนหน้าจะแกว่งแค่ไหน (มองไปข้างหน้า) |

**ตัวไหนสำคัญที่สุด?** ดูค่าเฉลี่ยของแต่ละ regime (หน่วย = ห่างจากปกติกี่ส่วนเบี่ยงเบน)

| | spy_ret | spy_vol21 | vix |
|---|---|---|---|
| 🟢 สงบ | +0.09 | −0.92 | −1.05 |
| 🟡 ปกติ | +0.03 | −0.56 | −0.38 |
| 🟠 ระวัง | −0.03 | +0.31 | +0.35 |
| 🔴 เครียด | −0.12 | **+1.66** | **+1.51** |

👉 **ความผันผวนกับ VIX** เป็นตัวแยก regime หลัก ส่วน return รายวันช่วยจับ "วันช็อก" เช่น 3 เม.ย. 2025

<details>
<summary>▶ ดูรายละเอียด: สูตรของ 3 feature</summary>

| ชื่อ | สูตร | ใช้ข้อมูลวันไหน | เข้าโมเดล |
|---|---|---|---|
| `spy_ret` | ln(P_t) − ln(P_t−1) [rd:37](code/regime_detection.py#L37) | ราคาปิดวัน t และ t−1 | HMM, K-Means |
| `spy_vol21` | std(spy_ret 21 วันล่าสุดรวมวัน t) × √252 [rd:41](code/regime_detection.py#L41) | t−20 ถึง t | HMM, K-Means |
| `vix` | ราคาปิด VIX วัน t [rd:42](code/regime_detection.py#L42) | วัน t | HMM, K-Means |

- คำนวณบนประวัติ SPY ทั้งหมดก่อนแล้วค่อยตัดช่วง ([rd:36](code/regime_detection.py#L36)) จึงไม่เสียวันแรก
- แถววันตลาดปิดที่หลุดมาในไฟล์ถูกตัดทิ้ง ([rd:33-34](code/regime_detection.py#L33))

</details>

<details>
<summary>▶ ดูรายละเอียด: 35 features ใน ml_features_6stocks.csv (ยังไม่ถูกใช้กับโมเดลใด)</summary>

ไฟล์นี้สร้างโดย [features_v2.py](../feature/features_v2.py) คิด**ต่อหุ้นต่อวัน** ใช้ข้อมูลถึงวัน t เท่านั้น งาน regime **ไม่ได้ใช้** ไฟล์นี้

แบ่งเป็น 3 กลุ่ม: **17** ราคาและ volume (p) + **9** technical (t) + **9** macro (m) = **35** ([fv2:145](../feature/features_v2.py#L145))

`r` = simple return, `lr` = log return, `c/o/h/l/v` = ราคาปิด/เปิด/สูง/ต่ำ/volume

| # | ชื่อ | สูตร | ข้อมูล | ความหมาย |
|---|---|---|---|---|
| 1–4 | `p1_ret_1d/5d/20d/60d` | c_t / c_t−w − 1 [fv2:86-88](../feature/features_v2.py#L86) | t−w..t | momentum |
| 5–7 | `p2_vol_5d/20d/60d` | std(lr, w) × √252 [fv2:90-91](../feature/features_v2.py#L90) | ≤ t | ความผันผวนจริง |
| 8 | `p3_vol_ratio_5_60` | vol5 / vol60 [fv2:93](../feature/features_v2.py#L93) | ≤ t | > 1 = แกว่งผิดปกติ |
| 9 | `p4_ewma_vol` | √(EWMA(lr², α=0.06) × 252) [fv2:95](../feature/features_v2.py#L95) | ≤ t | vol เน้นวันล่าสุด (RiskMetrics) |
| 10 | `p5_downside_vol_20d` | std(min(lr,0), 20) × √252 [fv2:97](../feature/features_v2.py#L97) | ≤ t | vol วันลง *(วันขึ้นถูกแทนด้วย 0 แล้วรวมคิด std ไม่ใช่สูตรมาตรฐาน)* |
| 11 | `p6_parkinson_vol_20d` | จากราคาสูง-ต่ำ [fv2:99](../feature/features_v2.py#L99) | ≤ t | vol ในวัน |
| 12 | `p7_hl_range` | (h − l)/c [fv2:101](../feature/features_v2.py#L101) | วัน t | ช่วงแกว่งในวัน |
| 13 | `p8_gap` | o_t / c_t−1 − 1 [fv2:103](../feature/features_v2.py#L103) | t−1, เปิดวัน t | ข่าวข้ามคืน |
| 14 | `p9_volume_z_20d` | z-score ของ volume [fv2:105](../feature/features_v2.py#L105) | ≤ t | volume ผิดปกติ |
| 15 | `p10_volume_ratio_5_20` | mean5(v)/mean20(v) [fv2:107](../feature/features_v2.py#L107) | ≤ t | ซื้อขายคึกขึ้นไหม |
| 16 | `p11_avg_corr_60d` | corr เฉลี่ยกับหุ้นอีก 5 ตัว [fv2:109-110](../feature/features_v2.py#L109) | ≤ t | กระจายความเสี่ยงได้ผลแค่ไหน |
| 17 | `p12_corr_spy_60d` | corr กับ SPY [fv2:112](../feature/features_v2.py#L112) | ≤ t | ตามตลาดแค่ไหน |
| 18 | `t13_atr_14_pct` | ATR 14 / c [fv2:115-116](../feature/features_v2.py#L115) | ≤ t | ช่วงราคาเฉลี่ย |
| 19–21 | `t14_dist_ma20/50/200` | c/MA − 1 [fv2:118-119](../feature/features_v2.py#L118) | ≤ t | ห่างเส้นแนวโน้ม |
| 22 | `t15_rsi_14` | RSI [fv2:121-124](../feature/features_v2.py#L121) | ≤ t | overbought / oversold |
| 23 | `t16_macd_hist` | MACD hist / c [fv2:126-127](../feature/features_v2.py#L126) | ≤ t | แรงของแนวโน้ม |
| 24 | `t17_drawdown_252d` | c / max 252 วัน − 1 [fv2:129](../feature/features_v2.py#L129) | ≤ t | ลงจากจุดสูงสุดรอบปี |
| 25–26 | `t18_skew_60d`, `t18_kurt_60d` | skew, kurtosis 60 วัน [fv2:131-132](../feature/features_v2.py#L131) | ≤ t | หางของการกระจาย |
| 27 | `m1_us10y_level` | yield 10 ปี [fv2:67](../feature/features_v2.py#L67) | ≤ t (เติมค่าล่าสุด ≤ 5 วัน [fv2:59](../feature/features_v2.py#L59)) | ระดับดอกเบี้ย |
| 28 | `m1_us10y_chg_20d` | เปลี่ยน 20 วัน [fv2:68](../feature/features_v2.py#L68) | ≤ t | ดอกเบี้ยขึ้นเร็วไหม |
| 29 | `m2_curve_10y_2y` | 10Y − 2Y [fv2:69](../feature/features_v2.py#L69) | ≤ t | curve ติดลบ = เตือนถดถอย |
| 30 | `m3_vix_level` | VIX [fv2:70](../feature/features_v2.py#L70) | ≤ t | ความกลัว |
| 31 | `m3_vix_chg_5d` | VIX เปลี่ยน 5 วัน [fv2:71](../feature/features_v2.py#L71) | ≤ t | กลัวเพิ่มเร็วไหม |
| 32 | `m4_dxy_ret_20d` | ดอลลาร์ 20 วัน [fv2:72](../feature/features_v2.py#L72) | ≤ t | ดอลลาร์แข็ง |
| 33 | `m5_oil_ret_20d` | น้ำมัน 20 วัน [fv2:73](../feature/features_v2.py#L73) | ≤ t | ต้นทุน เงินเฟ้อ |
| 34 | `m6_gold_ret_20d` | ทอง 20 วัน [fv2:74](../feature/features_v2.py#L74) | ≤ t | หนีไปสินทรัพย์ปลอดภัย |
| 35 | `spy_vol_20d` | vol SPY 20 วัน [fv2:75](../feature/features_v2.py#L75) | ≤ t | ความผันผวนตลาด |

**Target 3 ตัว (ข้อมูลอนาคต ห้ามใช้เป็น input)** [fv2:134-138](../feature/features_v2.py#L134)

| ชื่อ | คือ |
|---|---|
| `y_vol_next5d` | ความผันผวน 5 วันข้างหน้า |
| `y_var_breach_next` | พรุ่งนี้ขาดทุนเกิน VaR 95% หรือไม่ |
| `y_next_ret` | ผลตอบแทนพรุ่งนี้ |

**น่าจะช่วยทำนายความเสี่ยงอย่างไร** (เหตุผลเชิงการเงิน ยังไม่ได้ทดสอบ)
- กลุ่ม vol: ช่วงที่แกว่งแรงมักแกว่งแรงต่อ (volatility clustering)
- VIX และ macro: จับช่วงที่หุ้นทุกตัวเสี่ยงพร้อมกัน
- correlation: บอกว่ากระจายความเสี่ยงยังได้ผลไหม
- drawdown และระยะห่างจากเส้นแนวโน้ม: ช่วงที่หุ้นลงแรงมักผันผวนสูง

</details>

---

## 4. โมเดลทำงานอย่างไร ทีละขั้น

```
 ข้อมูล 3 ตัว ──► ① ปรับสเกล ──► ② K-Means (ตัวเทียบ)
                              └─► ③ HMM ──► ④ เลือกจำนวน regime ด้วย BIC ──► ⑤ ตั้งชื่อ
                                         └─► ⑥ คิดความน่าจะเป็นทีละวัน ──► ⑦ ใช้กับ VaR
```

### 4.1 ① ปรับสเกล (Standardize)

> **ใจความ:** แปลงทุกตัวเป็น "ห่างจากปกติกี่ส่วนเบี่ยงเบน" โดยใช้ค่าปกติจาก **train เท่านั้น**

- 🤔 **ทำไมต้องทำ:** VIX มีค่าประมาณ 19 แต่ return ประมาณ 0.0004 ถ้าไม่ปรับ โมเดลจะสนใจแต่ VIX
- 🚫 **ทำไมใช้แค่ train:** ถ้าใช้ทั้งชุด ค่า VIX 52 ในอนาคตจะรั่วเข้ามาในสเกลของอดีต (data leakage)
- 🎓 **เปรียบเทียบ:** เหมือนตัดเกรดอิงกลุ่มด้วยคะแนนของรุ่นที่ยังไม่ได้สอบ

<details>
<summary>▶ ดูรายละเอียด</summary>

z = (ค่า − mean ของ train) / std ของ train ([rd:264-265](code/regime_detection.py#L264))

| feature | mean | std |
|---|---|---|
| spy_ret | 0.000355 | 0.010936 |
| spy_vol21 | 0.1631 | 0.0640 |
| vix | 19.26 | 5.59 |

</details>

### 4.2 ② K-Means: ตัวเทียบขั้นต่ำ

> **ใจความ:** แยกวันเป็น 3 กองตามความคล้าย **ไม่มีความจำ** จึงสลับไปมาบ่อย

| | K-Means | HMM |
|---|---|---|
| เปลี่ยน regime ใน train | 🔁 **185 ครั้ง** | ✅ 27 ครั้ง |
| อยู่ใน regime เดิมเฉลี่ย | 4.3 วัน | 28.6 วัน |

- ⚠️ K-Means แยกกลุ่มตาม**ทิศ return วันนั้น**เป็นหลัก กลุ่ม "ปกติ" เฉลี่ย **+1.31%/วัน** ส่วนกลุ่ม "เครียด" **−1.25%/วัน**
- ผลคือวันที่ตลาดเด้งแรงกลางวิกฤตถูกเรียกว่า "ปกติ" ซึ่งผิดความหมาย

<details>
<summary>▶ ดูรายละเอียด</summary>

- ขั้นตอน ([rd:270-274](code/regime_detection.py#L270)): วาง centroid 3 จุด → จัดวันเข้ากลุ่มที่ใกล้สุด → ย้าย centroid ไปค่าเฉลี่ย → วนซ้ำจนนิ่ง
- ตัวเลขมาจาก [regime_switches.csv](reports/tables/regime_switches.csv) และ [regime_stats.csv](reports/tables/regime_stats.csv) (vol ของกลุ่มปกติ 13.5% กับเครียด 14.9% ต่างกันน้อย)

</details>

### 4.3 ③ HMM (Hidden Markov Model): ตัวหลัก

> **ใจความ:** ใช้ทั้ง "วันนี้หน้าตาเป็นอย่างไร" **และ** "เมื่อวานอยู่ regime ไหน"

🌦️ **เปรียบเทียบ: เดาฤดูจากอุณหภูมิ**
- เรามองไม่เห็น "ฤดู" ตรง ๆ (hidden state) เห็นแค่อุณหภูมิรายวัน
- ฤดูอยู่นาน วันหนาววันเดียวกลางหน้าร้อนไม่ได้แปลว่าเข้าฤดูหนาว

HMM มี 3 ส่วน

| ส่วน | คืออะไร | ในงานนี้ |
|---|---|---|
| **State** | สภาวะที่ซ่อนอยู่ | 4 regime |
| **Transition matrix** | โอกาสย้าย regime จากวันนี้ไปพรุ่งนี้ | อยู่ที่เดิมประมาณ 97% ต่อวัน |
| **Emission (Gaussian)** | ถ้าอยู่ regime นี้ ตัวเลขวันนี้น่าจะเป็นแบบไหน | แต่ละ regime มีค่าเฉลี่ยและความกว้างของตัวเอง |

**โอกาสย้าย regime วันต่อวัน**

| จาก ↓ ไป → | 🟢 | 🟡 | 🟠 | 🔴 |
|---|---|---|---|---|
| 🟢 สงบ | **97%** | 3% | 0 | 0 |
| 🟡 ปกติ | 3% | **97%** | 1% | 0 |
| 🟠 ระวัง | 0 | 1% | **97%** | 2% |
| 🔴 เครียด | 0 | 0 | 3% | **97%** |

👉 ตลาด**ไต่ระดับทีละขั้น** จากสงบไม่กระโดดไปเครียดในวันเดียว

<details>
<summary>▶ ดูรายละเอียด</summary>

- fit ด้วย EM (Baum-Welch) บน train เท่านั้น ลอง 10 seed ([rd:86-103](code/regime_detection.py#L86))
- ค่าจริงอยู่ใน [hmm_transition_matrix.csv](reports/tables/hmm_transition_matrix.csv): เส้นทแยง 0.973 / 0.966 / 0.967 / 0.974
- อยู่นานเฉลี่ย = 1/(1 − ค่าทแยง) = 37 / 29 / 30 / 39 วัน
- Emission: feature 3 ตัวกระจายแบบปกติหลายมิติ มีค่าเฉลี่ย μ และ covariance เต็ม 3×3 ในแต่ละ regime

</details>

### 4.4 ④ เลือกจำนวน regime ด้วย BIC

> **ใจความ:** BIC = คะแนนอธิบายข้อมูล **หัก** ค่าปรับความซับซ้อน ยิ่ง**ต่ำ**ยิ่งดี

| จำนวน regime | BIC | regime เล็กสุด | |
|---|---|---|---|
| 2 | 4,606 | 50% | |
| 3 | 4,043 | 30% | |
| **4** | **3,613** | **19%** | ✅ **เลือก** |

- ⚠️ BIC ยังลดลงเรื่อย ๆ ถึง 4 ซึ่งเป็นค่าสูงสุดที่ลอง **ไม่ได้ลอง 5 ขึ้นไป**

<details>
<summary>▶ ดูรายละเอียด</summary>

- BIC = −2 × log-likelihood + k × ln(801) ([rd:284-285](code/regime_detection.py#L284))
- k = จำนวนพารามิเตอร์ ([rd:53-59](code/regime_detection.py#L53)) = 21 / 35 / 51 สำหรับ 2 / 3 / 4 state
- log-likelihood = −2232.7 / −1904.7 / −1635.9
- กฎการเลือก ([rd:294-307](code/regime_detection.py#L294)): BIC ต่ำสุด และทุก regime ≥ 5%

</details>

### 4.5 ⑤ ตั้งชื่อ regime

> **ใจความ:** เรียงตามความผันผวนเฉลี่ยจากต่ำไปสูง แล้วตั้งชื่อ 🟢 → 🟡 → 🟠 → 🔴

- เลขที่ HMM ให้มา (0, 1, 2, 3) ไม่มีความหมาย จึงต้องเรียงใหม่ ([rd:106-109](code/regime_detection.py#L106), [rd:282](code/regime_detection.py#L282))
- ชื่อมาจาก**ความผันผวน** ไม่ใช่ราคาขึ้นหรือลง ช่วง "เครียด" บางช่วง SPY ก็บวกได้

### 4.6 ⑥ คิดความน่าจะเป็นทีละวัน (filtered) และทำไมห้ามใช้ Viterbi กับ test

> **ใจความ:** ทุกเย็นอัปเดตความเชื่อด้วย**ข้อมูลถึงวันนั้นเท่านั้น** ไม่แอบดูอนาคต

**3 ขั้นต่อวัน (forward algorithm)**

```
 ความน่าจะเป็นเมื่อวาน ──× transition──► ความเชื่อก่อนเห็นวันนี้ (prior)
                                               │
                                  × ข้อมูลวันนี้เข้ากับ regime ไหน (likelihood)
                                               │
                                               ▼
                               ปรับให้รวมเป็น 100% = filtered probability
```

![filtered probabilities](reports/figures/hmm_filtered_probabilities.png)
*แต่ละวันมีความน่าจะเป็นของ 4 regime รวมกัน 100% ช่วงที่สีผสมกัน = โมเดลไม่แน่ใจ*

| | 📺 Filtered (ที่ใช้) | 🎬 Viterbi (ห้ามใช้กับ test) |
|---|---|---|
| ใช้ข้อมูล | ถึงวันนั้น | **ทั้งเส้น รวมอนาคต** |
| เปรียบเทียบ | ดูบอลสดแล้วเดาว่าใครได้เปรียบ | ดูไฮไลต์หลังจบเกม |
| ในโค้ด | test และ train | train เท่านั้น ใช้ดูย้อนหลัง |

🔎 **ตัวอย่างจริงว่า Viterbi "แอบดูอนาคต"**
- **11 ก.พ. 2022:** Viterbi บอก 🔴 แต่ filtered บอก 🟠 เพราะ Viterbi เห็นแล้วว่าวันที่ 14 ตลาดจะเครียด
- **28–29 มี.ค. 2022:** Viterbi บอกว่าจบเครียดแล้ว เพราะเห็นว่าวันถัดไปสงบลง แต่ ณ วันนั้นยังไม่มีใครรู้
- ถ้าใช้ Viterbi กับ test ผล backtest จะดีเกินจริง = **look-ahead (โกง)**

<details>
<summary>▶ ดูรายละเอียด</summary>

- forward algorithm เขียนเอง [rd:62-83](code/regime_detection.py#L62): prior [rd:82](code/regime_detection.py#L82), likelihood [rd:69-72](code/regime_detection.py#L69), ปรับรวมเป็น 1 [rd:80](code/regime_detection.py#L80)
- regime ของวัน = ความน่าจะเป็นสูงสุด ([rd:321-322](code/regime_detection.py#L321)) ช่วง test เดินต่อจาก train ด้วยพารามิเตอร์เดิม ไม่ fit ใหม่ ([rd:314](code/regime_detection.py#L314))
- ตรวจว่าตรงกับ hmmlearn ถ้าไม่ตรงโปรแกรมหยุด ([rd:317-318](code/regime_detection.py#L317))
- `predict()` (Viterbi) และ `predict_proba()` (smoothed) ใช้ข้อมูลทั้งเส้น ใช้กับ train เท่านั้น ([rd:280](code/regime_detection.py#L280), [rd:323](code/regime_detection.py#L323))
- บน train ป้ายสองแบบต่างกัน 28 จาก 801 วัน (3.5%)

</details>

### 4.7 ⑦ VaR ตาม regime และ Kupiec test

> **ใจความ:** ดู regime **เมื่อวาน** แล้วเลือก VaR ให้เหมาะ เหมือนดูพยากรณ์อากาศก่อนเลือกขนาดร่ม ☂️

| VaR 95% ของ Equal_6 | 🟢 สงบ | 🟡 ปกติ | 🟠 ระวัง | 🔴 เครียด | VaR ปกติ (ค่าเดียว) |
|---|---|---|---|---|---|
| ขาดทุนไม่เกิน (ต่อวัน) | 0.81% | 1.08% | 1.22% | 1.68% | 1.22% |

- **Breach** = วันที่ขาดทุนจริงเกิน VaR ที่ 95% ควรเกิดประมาณ 5% ของวัน
- **Kupiec test** ถามว่าจำนวน breach ที่เห็น "ต่างจากที่ควรเป็นเกินกว่าจะเป็นแค่โชค" หรือไม่ p < 0.05 = ไม่ผ่าน

![var backtest](reports/figures/var_backtest_by_regime.png)
*เส้นเทา = ผลตอบแทนรายวัน · เส้นฟ้าประ = VaR ปกติ · เส้นดำขั้นบันได = VaR ตาม regime · วงฟ้าและจุดดำ = วันที่ขาดทุนเกิน*

**ผลช่วง test (453 วัน)**

| พอร์ต | VaR 95% ปกติ | VaR 95% ตาม regime | ควรเป็น |
|---|---|---|---|
| Equal_6 | 28 ครั้ง ✅ (p = 0.27) | 32 ครั้ง ✅ ฉิวเฉียด (p = 0.06) | 22.7 |
| Sharpe_Rank1 | 32 ครั้ง ✅ ฉิวเฉียด (p = 0.06) | 33 ครั้ง ❌ (p = 0.04) | 22.7 |

👉 VaR ตาม regime ทำให้พลาด**มากขึ้น**เล็กน้อย ไม่ได้ดีขึ้น

<details>
<summary>▶ ดูรายละเอียด</summary>

- VaR ปกติ = quantile 5% (หรือ 1%) ของผลตอบแทนทุกวันใน train ([rpa:79](code/regime_portfolio_analysis.py#L79))
- VaR ตาม regime ([rpa:71](code/regime_portfolio_analysis.py#L71), [rpa:81-88](code/regime_portfolio_analysis.py#L81)): ใช้วัน train ที่ regime ของวันก่อนหน้าตรงกัน (201 / 230 / 211 / 158 วัน) คิดครั้งเดียวจาก train ไม่อัปเดตระหว่าง test
- ใช้ regime ของวัน t−1 เพราะป้ายวัน t คิดจาก return วัน t เอง ([rpa:7-8](code/regime_portfolio_analysis.py#L7))
- Kupiec ([rpa:18-29](code/regime_portfolio_analysis.py#L18)): LR = −2[ln L(p) − ln L(x/n)] ~ χ²(1) เช่น Equal_6 28 จาก 453 ได้ p = 0.265 จึงผ่าน
- ผลเต็มใน [var_regime_conditional.csv](reports/tables/var_regime_conditional.csv) และ [var_breaches_by_regime.csv](reports/tables/var_breaches_by_regime.csv)

</details>

---

## 5. ตัวอย่างจริง: วันที่ 3–4 เม.ย. 2025

> **ใจความ:** ไล่ดูว่าโมเดลตัดสินวันวิกฤตอย่างไร (ตัวเลขทุกตัวมาจากการรันโค้ดจริง)

**📅 3 เม.ย. 2025: วันแรกที่ตลาดร่วงหลังประกาศภาษี**

```
 ① ข้อมูลวันนั้น      SPY −5.05%      vol21 25.8%      VIX 30.0
                         │               │               │
 ② ปรับสเกล           −4.65σ          +1.49σ          +1.92σ      (ผิดปกติมาก)
                         └───────────────┼───────────────┘
                                         ▼
 ③ เช้านั้นโมเดลเชื่อว่า      🟠 ระวัง 97%   🔴 เครียด 2%
    แต่ข้อมูลวันนี้เข้ากับ 🔴 มากกว่า 🟠 ถึงประมาณ 27 ล้านเท่า
                                         ▼
 ④ เย็นนั้นสรุป              🔴 เครียด 100%   ← จับได้ตั้งแต่วันแรก
```

**💰 แล้ว VaR ของพอร์ตเป็นอย่างไร** (VaR ใช้ regime ของ**เมื่อวาน**)

| วัน | regime เมื่อวาน | VaR 95% ที่ใช้ | ผลตอบแทนจริง Equal_6 | |
|---|---|---|---|---|
| 3 เม.ย. | 🟠 ระวัง | 1.22% | **+1.48%** 😮 | ✅ ไม่เกิน (หุ้นป้องกันกลับขึ้น) |
| 4 เม.ย. | 🔴 เครียด | 1.68% (ปกติ 1.22%) | **−4.42%** | ❌ เกินทั้งสองแบบ |

👉 VaR ตาม regime ขยับขึ้นถูกทาง (1.22% → 1.68%) แต่ยังน้อยกว่าขาดทุนจริงมาก เพราะเรียนจากวิกฤตปี 2022 ที่รุนแรงน้อยกว่า

<details>
<summary>▶ ดูรายละเอียด: ตัวเลขทุกขั้น</summary>

**feature → z-score** (z = (ค่า − mean) / std เช่น VIX: (30.02 − 19.26) / 5.59 = 1.92)

| วัน | SPY ปิด | spy_ret | z | spy_vol21 | z | VIX | z |
|---|---|---|---|---|---|---|---|
| 2 เม.ย. | 564.52 | +0.63% | +0.54 | 19.9% | +0.57 | 21.51 | +0.40 |
| **3 เม.ย.** | 536.70 | −5.05% | −4.65 | 25.8% | +1.49 | 30.02 | +1.92 |
| 4 เม.ย. | 505.28 | −6.03% | −5.55 | 32.1% | +2.47 | 45.31 | +4.66 |

**forward algorithm ของวันที่ 3 เม.ย.**

| | 🟢 | 🟡 | 🟠 | 🔴 |
|---|---|---|---|---|
| ความน่าจะเป็นเมื่อวาน | 0.000 | 0.000 | 0.9997 | 0.0003 |
| prior (× transition) | 0.000 | 0.014 | 0.967 | 0.019 |
| log-likelihood วันนี้ | −227.4 | −72.2 | −23.5 | −6.4 |
| **ผลลัพธ์** | 0.000 | 0.000 | 0.000 | **1.000** |

ต่างกัน e^17 ≈ 27 ล้านเท่า ชนะ prior ที่เสียเปรียบประมาณ 50 เท่าได้ขาด

**VaR ทั้งสองพอร์ต**

| พอร์ต | วัน | regime เมื่อวาน | 95% ปกติ | 95% regime | 99% ปกติ | 99% regime | จริง |
|---|---|---|---|---|---|---|---|
| Equal_6 | 3 เม.ย. | ระวัง | 1.22% | 1.22% | 2.22% | 2.21% | +1.48% |
| Equal_6 | 4 เม.ย. | เครียด | 1.22% | 1.68% | 2.22% | 2.71% | −4.42% |
| Sharpe_Rank1 | 3 เม.ย. | ระวัง | 1.29% | 1.45% | 2.31% | 2.44% | +0.85% |
| Sharpe_Rank1 | 4 เม.ย. | เครียด | 1.29% | 1.73% | 2.31% | 3.28% | −4.52% |

ตรวจแล้วว่าป้ายที่คำนวณได้ตรงกับ `data/regimes.csv` ทุกวัน

</details>

---

## 6. วิธีอ่านกราฟและตาราง

### 🖼️ กราฟ 4 รูป

| รูป | ดูอะไร |
|---|---|
| [regime_timeline.png](reports/figures/regime_timeline.png) | HMM (ล่าง) เป็นช่วงยาว K-Means (บน) สลับทุกวัน · ป้ายแดง = ช่วงเครียดพร้อมวันที่ |
| [hmm_filtered_probabilities.png](reports/figures/hmm_filtered_probabilities.png) | สีผสมกัน = โมเดลไม่แน่ใจ |
| [stock_beta_vol_by_regime.png](reports/figures/stock_beta_vol_by_regime.png) | แท่งแดง (เครียด): beta ยังต่ำกว่า 0.5 แต่ความผันผวนสูงสุด |
| [var_backtest_by_regime.png](reports/figures/var_backtest_by_regime.png) | วงฟ้า/จุดดำ = วันที่ขาดทุนเกิน VaR · กระจุกตัวในช่วงพื้นแดงและส้ม |

![stock beta vol](reports/figures/stock_beta_vol_by_regime.png)
*หุ้นทั้ง 6 ตัวยังเป็นหุ้นป้องกันตอนเครียด (beta 0.24–0.46) แต่ความสัมพันธ์ระหว่างหุ้นเพิ่มจาก 0.32 เป็น 0.52 การกระจายความเสี่ยงจึงช่วยได้น้อยลงตอนที่ต้องการที่สุด*

<details>
<summary>▶ ดูรายละเอียด: ตาราง CSV แต่ละไฟล์</summary>

| ไฟล์ | บอกอะไร | ดูตรงไหน |
|---|---|---|
| `data_check.csv` | ปัญหาของ input | ต้องไม่มี "หยุด" (ตอนนี้ 0 หยุด, 2 เตือน, 12 แจ้ง) |
| `hmm_bic.csv` | ผล HMM 2/3/4 state | `BIC`, `chosen`, `reason` |
| `hmm_transition_matrix.csv` | โอกาสย้าย regime | เส้นทแยง, `ระยะเวลาเฉลี่ย_วัน` |
| `hmm_state_means.csv` | หน้าตาของแต่ละ regime | vol และ VIX ต้องเพิ่มตามลำดับ |
| `regime_stats.csv` | วัน %, VIX, vol แยก regime × train/test | เทียบ train กับ test |
| `regime_switches.csv` | จำนวนครั้งที่เปลี่ยน regime | K-Means สลับบ่อยกว่า |
| `sanity_check.csv` | ผ่านไหม: ปี 2022, เม.ย. 2025 | `passed`, `result` |
| `regime_periods*.csv` | วันเริ่ม-จบของแต่ละช่วง | ตอบ "ช่วงไหนเครียด" |
| `stock_by_regime.csv` | หุ้น × regime: vol, beta, corr | แถว เครียด |
| `correlation_by_regime.csv` | corr เฉลี่ยระหว่างหุ้น | 0.32 → 0.52 |
| `var_breaches_by_regime.csv` | VaR ปกติ แยกตาม regime เมื่อวาน | แถว เครียด: 8 ครั้ง (คาด 1.9) |
| `var_regime_conditional.csv` | VaR ตาม regime | แถว `ทั้งหมด`, `warning` |

ทุกไฟล์อยู่ใน [reports/tables/](reports/tables/)

</details>

---

## 7. คำถามที่อาจารย์น่าจะถาม

**❓ ทำไมใช้ HMM ไม่ใช้ K-Means?**
💬 วิกฤตไม่ได้จบในวันเดียว HMM จำได้ว่าเมื่อวานอยู่ไหน จึงให้ regime ต่อเนื่อง (เปลี่ยน 27 ครั้ง เทียบกับ 185 ครั้ง) ส่วน K-Means แยกตามทิศ return รายวัน วันที่ตลาดเด้งกลางวิกฤตจึงกลายเป็น "ปกติ"

**❓ ทำไมต้อง 4 regime?**
💬 BIC ต่ำสุดในที่ลอง ทุก regime มีวันอย่างน้อย 19% และตีความได้ชัด (vol 10 / 13 / 18 / 27%) แต่ยอมรับว่ายังไม่ได้ลอง 5 regime ขึ้นไป

**❓ กันการแอบดูอนาคต (look-ahead) อย่างไร?**
💬 มี 4 ชั้น
1. แบ่งข้อมูลตามเวลา
2. ปรับสเกลและสอนโมเดลบน train เท่านั้น
3. test ใช้ความน่าจะเป็นจากข้อมูลถึงวันนั้น ไม่ใช้ Viterbi
4. VaR วันนี้ใช้ regime ของเมื่อวาน

**❓ ML ช่วยเรื่อง VaR ได้จริงไหม?**
💬 ถ้าวัดจากจำนวนวันที่ขาดทุนเกิน VaR **ยังไม่ช่วย** (Equal_6: 28 เป็น 32 ครั้ง) แต่ใช้**เตือนภัย**ได้: หลังวันเครียด VaR ปกติพลาด 8 ครั้ง จากที่ควรพลาด 1.9 (p = 0.001)

**❓ ข้อมูลช่วงเครียดน้อยไปไหม?**
💬 ใช่ train มีวันเครียด 158 วัน เกือบทั้งหมดจากปี 2022 ส่วน test มีวันหลังเครียดแค่ 38 วัน ผลทดสอบในกลุ่มนี้จึงไม่แน่นอนสูง ตารางมีคำเตือนกำกับไว้

**❓ ทำไมไม่ใช้ LSTM?**
💬 regime ไม่มีเฉลย แต่ LSTM ต้องมีเฉลยให้เรียน · ข้อมูล 801 วันน้อยเกินสำหรับ deep learning · HMM อธิบายได้ว่าแต่ละ regime หน้าตาอย่างไรและย้ายกันอย่างไร ส่วน LSTM เป็นกล่องดำ

**❓ ทำไมไม่ใช้ 35 features?**
💬 regime เป็นสภาวะของตลาดทั้งระบบ จึงใช้ข้อมูลระดับตลาดวันละ 1 แถว ส่วน 35 features เป็นข้อมูลรายหุ้น สำหรับโมเดลทำนายความเสี่ยงที่ยังไม่ได้สร้าง

**❓ ทำไม VaR ตาม regime ยังพลาดวันที่ 4 เม.ย. 2025?**
💬 VaR เรียนจากอดีต วิกฤตใน train (2022) รุนแรงน้อยกว่าเม.ย. 2025 และ VaR ไม่ได้อัปเดตระหว่าง test

**❓ ผลของ Sharpe_Rank1 เชื่อได้แค่ไหน?**
💬 น้ำหนักพอร์ตเลือกด้วยข้อมูลถึง 6 มิ.ย. 2025 ซึ่งทับกับ test ประมาณ 4 เดือน จึงให้ดู Equal_6 เป็นหลัก
