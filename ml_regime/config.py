"""ค่าตั้งทั้งหมดของงาน ML regime รวมไว้ที่เดียว

ไฟล์ input อ่านจากโฟลเดอร์เดิมของโปรเจกต์ (อ่านอย่างเดียว ไม่คัดลอก ไม่เขียนทับ)
output ทุกอย่างเขียนลงในโฟลเดอร์ ml_regime เท่านั้น
"""
from pathlib import Path

# ---------- ตำแหน่งโฟลเดอร์ ----------
ML_DIR = Path(__file__).resolve().parent          # .../Final-project/ml_regime
PROJECT_DIR = ML_DIR.parent                        # .../Final-project
DATA_OUT = ML_DIR / "data"
FIG_DIR = ML_DIR / "reports" / "figures"
TABLE_DIR = ML_DIR / "reports" / "tables"

# ---------- ไฟล์ input (อ่านอย่างเดียว) ----------
DAILY_RETURNS = PROJECT_DIR / "data" / "daily_returns.csv"        # log return หุ้น 6 ตัว จาก yfinance Adj Close
INVESTING_DIR = PROJECT_DIR / "feature"                           # ไฟล์ราคาจาก Investing.com
SPY_KEYWORD = "SPY"                                               # หาไฟล์ SPY จากคำในชื่อไฟล์
VIX_KEYWORD = "Volatility"                                        # ไฟล์ CBOE Volatility Index
ML_FEATURES = PROJECT_DIR / "feature" / "ml_features_6stocks.csv" # ใช้แค่ตรวจใน data_check (ถ้ามี)
LOCKED_PORTFOLIOS = PROJECT_DIR / "data" / "sharpe_locked_portfolio.csv"

STOCKS = ["JNJ", "DUK", "KO", "WM", "WMT", "KHC"]

# ---------- แบ่ง train / test (แบ่งตามเวลา ไม่สุ่ม) ----------
# ใช้วันที่ตาม prompt ของกลุ่ม เพื่อให้ช่วงร่วงต้น เม.ย. 2025 อยู่ใน test
# หมายเหตุ: grid_search.py ใน repo นี้แบ่ง 70/30 ที่ train ถึง 2025-06-06 / test เริ่ม 2025-06-09
# ถ้าต้องการให้ตรงกับ grid search ของ repo ให้เปลี่ยนสองบรรทัดนี้
TRAIN_END = "2025-02-14"
TEST_START = "2025-02-18"

# ---------- Features ระดับตลาด ----------
VOL_WINDOW = 21            # วันซื้อขายของ rolling std ของ SPY (ประมาณ 1 เดือน)
TRADING_DAYS = 252         # ใช้ annualize

# ---------- โมเดล ----------
SEED = 42                  # K-Means และงานสุ่มอื่น ๆ
KMEANS_K = 3
HMM_STATES = (2, 3, 4)
HMM_SEEDS = range(10)      # รันแต่ละจำนวน state 10 seed เลือก log-likelihood สูงสุด
HMM_N_ITER = 200
HMM_COVARIANCE = "full"
MIN_REGIME_SHARE = 0.05    # ทุก regime ต้องมีอย่างน้อย 5% ของวัน train
MIN_PERIOD_DAYS = 10       # ช่วง regime ที่ยาว >= 10 วันซื้อขาย ถือเป็น "ช่วงหลัก" (ตาราง/ป้ายบนกราฟ)

# ชื่อ regime เรียงจากความผันผวนต่ำไปสูง (ตามจำนวน state)
REGIME_NAMES = {
    2: ["สงบ", "เครียด"],
    3: ["สงบ", "ปกติ", "เครียด"],
    4: ["สงบ", "ปกติ", "ระวัง", "เครียด"],
}
REGIME_COLORS = {"สงบ": "#2e9e44", "ปกติ": "#f2c200", "ระวัง": "#f28a00", "เครียด": "#d62f2f"}
REGIME_LABELS_EN = {"สงบ": "Calm", "ปกติ": "Normal", "ระวัง": "Elevated", "เครียด": "Stress"}

# ---------- Sanity check ----------
SANITY_YEAR = 2022                 # ปีที่ตลาดผันผวน ควรเป็น ปกติ/เครียด เป็นส่วนใหญ่
STRESS_EVENT_START = "2025-04-03"  # วันแรกที่ตลาดเริ่มร่วงแรง (ภาษีนำเข้าสหรัฐฯ ต้น เม.ย. 2025)

# ---------- พอร์ตสำหรับขั้นที่ 2 ----------
CONFIDENCES = (0.95, 0.99)
# พอร์ต Sharpe อันดับ 1: อ่านจาก sharpe_locked_portfolio.csv ของ repo (Validation_Rank = 1)
# ถ้าต้องการกำหนดน้ำหนักเอง ใส่เป็น dict % เช่น {"KO": 35, "JNJ": 21, "DUK": 9, "WM": 35}
SHARPE_WEIGHTS_PCT = None
SHARPE_RANK = 1
MIN_DAYS_WARNING = 60      # regime ที่มีวัน test น้อยกว่านี้ ให้เตือนเรื่องความไม่แน่นอนทางสถิติ
