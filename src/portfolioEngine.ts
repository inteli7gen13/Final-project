/**
 * portfolioEngine.ts
 * ------------------------------------------------------------------
 * คำนวณ grid search เลือกกลุ่มหุ้น + น้ำหนัก, Historical/Parametric VaR, CVaR,
 * drawdown และ backtest ในเบราว์เซอร์ (ไม่ต้องใช้ไลบรารีภายนอก)
 *
 * ตรรกะตรงกับ Python ของโปรเจกต์ (grid_search.py / export_dashboard_data.py):
 *  - Historical VaR = ลบของ quantile แบบ linear (เหมือน numpy / Excel PERCENTILE.INC)
 *  - แบ่งข้อมูลตามเวลา train / test, เลือกพอร์ตจาก train แล้ววัดผลบน test
 *  - Sharpe = (ผลตอบแทนเฉลี่ย x 252 - rf) / (std x sqrt(252)) คำนวณจาก log return
 *  - ข้อมูลเข้าเป็น log return: รวมพอร์ตด้วย ln(1 + Σ w (e^r - 1)), ทบต้นด้วย exp(r)
 *  - VaR / CVaR อยู่ในหน่วย log return: เงินที่เสีย = (1 - e^(-VaR)) x เงินลงทุน
 *
 * วิธีใช้:  const result = analyze(returnsData, { amount, confidence, goal, maxWeight });
 */

export type Goal = "sharpe" | "min_vol" | "min_var" | "max_return";

export type VarMethod = "historical" | "parametric" | "average" | "max";

export const VAR_METHOD_LABELS: Record<VarMethod, string> = {
  historical: "Historical VaR",
  parametric: "Parametric VaR",
  average: "เฉลี่ย Historical + Parametric",
  max: "ค่าสูงสุดของสองวิธี (ระมัดระวัง)",
};

export const GOAL_LABELS: Record<Goal, string> = {
  sharpe: "Sharpe สูงสุด",
  min_vol: "ความเสี่ยงต่ำสุด",
  min_var: "VaR ต่ำสุด",
  max_return: "ผลตอบแทนสูงสุด",
};

/**
 * ข้อมูล log return รายวัน: returns[วัน][หุ้น] = ln(P_t / P_{t-1}) เป็นทศนิยม
 * (0.01 ≈ +1.005% แบบ simple) ค่าที่หายใส่ null
 * ห้ามเอาค่าเหล่านี้คูณน้ำหนักแล้วบวกกันตรง ๆ ให้ใช้ portfolioSeries
 */
export interface ReturnsData {
  dates: string[]; // "YYYY-MM-DD" เรียงจากเก่าไปใหม่
  stocks: string[];
  returns: (number | null)[][];
}

export interface Settings {
  amount: number; // เงินลงทุน
  confidence: number; // ระดับ VaR เช่น 0.95 หรือ 0.99 (รับ 0.80 - 0.999)
  goal: Goal; // เป้าหมายพอร์ต
  varMethod?: VarMethod; // วิธีคำนวณ VaR (ค่าเริ่มต้น "historical")
  maxWeight: number; // น้ำหนักสูงสุดต่อหุ้น เช่น 0.4
  minWeight?: number; // น้ำหนักต่ำสุดต่อหุ้นที่เลือก (ค่าเริ่มต้น 0.10)
  step?: number; // ขั้นของน้ำหนัก (ไม่ระบุ: 0.10 หรือ 0.05 อัตโนมัติถ้าเพดานน้ำหนักไม่ลงตัวกับ 10%)
  groupSize?: number; // จำนวนหุ้นในพอร์ต (ไม่ระบุ: 4 หรือมากกว่าอัตโนมัติถ้าเพดานน้ำหนักต่ำจนรวมไม่ถึง 100%)
  trainRatio?: number; // สัดส่วนข้อมูล train (ค่าเริ่มต้น 0.7)
  riskFree?: number; // อัตราดอกเบี้ยปลอดความเสี่ยงต่อปี (ค่าเริ่มต้น 0.02)
  topN?: number; // จำนวนอันดับที่แสดง (ค่าเริ่มต้น 10)
  minSharpe?: number; // เกณฑ์ backtest: Sharpe > (ค่าเริ่มต้น 0.80)
  maxDrawdownLimit?: number; // เกณฑ์ backtest: Max Drawdown < (ค่าเริ่มต้น 0.15)
}

export interface CoreMetrics {
  annualReturn: number;
  annualVol: number;
  sharpe: number | null;
  var: number; // 1 วัน หน่วย log return (0.0194 -> เสียเงิน 1 - e^-0.0194 = 1.92%) ค่าบวก = ขาดทุน
  cvar: number;
}

export interface RankingRow {
  rank: number;
  stocks: string[];
  weights: Record<string, number>;
  train: CoreMetrics;
  test: CoreMetrics;
  selected: boolean;
}

export interface BacktestCriterion {
  name: string;
  rule: string;
  value: number | null;
  passed: boolean;
}

export interface AnalysisResult {
  settings: Required<Settings>;
  effectiveMaxWeight: number; // น้ำหนักสูงสุดที่ใช้จริง (ปัดลงให้ตรงขั้น step)
  warnings: string[];
  period: {
    start: string;
    end: string;
    tradingDays: number;
    trainDays: number;
    testDays: number;
    testStart: string;
    droppedRows: number;
  };
  weights: Record<string, number>; // น้ำหนักของพอร์ตที่เลือก
  allocation: { stock: string; weight: number }[];
  overview: {
    totalReturn: number;
    currentValue: number;
    annualReturn: number;
    annualVol: number;
    sharpe: number | null;
    var: number;
    varAmount: number;
    historicalVar: number;
    historicalVarAmount: number;
    parametricVar: number;
    parametricVarAmount: number;
    cvar: number;
    maxDrawdown: number; // ค่าลบ
    benchmarkTotalReturn: number; // ถือเท่ากันทุกหุ้น
    benchmarkAnnualReturn: number;
    benchmarkAnnualVol: number;
    benchmarkSharpe: number | null;
    profit: number; // กำไร (บาท) = มูลค่าปัจจุบัน - เงินลงทุน
    outperformance: number; // ผลตอบแทนรวมของพอร์ต - ของถือเท่ากัน (สัดส่วน)
    volDiffVsBenchmark: number; // ความผันผวนพอร์ต - ของถือเท่ากัน (ลบ = ต่ำกว่า)
    note: string;
  };
  chart: { date: string; portfolio: number; equalWeight: number }[]; // มูลค่าเป็นเงิน
  ranking: RankingRow[];
  stockTable: {
    rank: number; // จัดอันดับตาม Sharpe รายหุ้น
    stock: string;
    annualReturn: number;
    annualVol: number;
    sharpe: number | null;
    weight: number; // น้ำหนักในพอร์ตที่เลือก (0 = ไม่เลือก)
    selected: boolean;
  }[];
  correlation: { stocks: string[]; matrix: number[][] };
  stockVar: { stock: string; var95: number; var99: number }[];
  varChart: {
    bins: { fromPct: number; toPct: number; count: number }[];
    historicalVar: number;
    parametricVar: number;
    chosenVar: number; // VaR ของวิธีที่เลือก
    method: VarMethod;
  };
  backtest: {
    start: string;
    end: string;
    tradingDays: number;
    varUsed: number;
    varBreaches: number;
    expectedBreaches: number;
    breachLimit: number;
    maxDrawdown: number;
    recoveryDays: number | null;
    sharpe: number | null;
    vsBenchmark: number;
    drawdown: { date: string; drawdown: number }[];
    criteria: BacktestCriterion[];
    allPassed: boolean;
  };
}

const TRADING_DAYS = 252;

// ---------------------------------------------------------------- สถิติพื้นฐาน

function mean(x: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i];
  return s / x.length;
}

function std(x: ArrayLike<number>, m: number): number {
  if (x.length < 2) return NaN;
  let s = 0;
  for (let i = 0; i < x.length; i++) s += (x[i] - m) * (x[i] - m);
  return Math.sqrt(s / (x.length - 1));
}

/** quantile แบบ linear interpolation (เหมือน numpy default / Excel PERCENTILE.INC) */
function quantile(values: ArrayLike<number>, p: number): number {
  if (values.length === 0) return NaN;
  const a = Float64Array.from(values as ArrayLike<number>).sort();
  const pos = p * (a.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return a[lo] + (a[hi] - a[lo]) * (pos - lo);
}

/** ค่า z ของการแจกแจงปกติมาตรฐาน (Acklam, ความคลาดเคลื่อน ~1e-9) */
function normInv(p: number): number {
  const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.38357751867269e2, -3.066479806614716e1, 2.506628277459239];
  const b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
  const c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
  const plow = 0.02425;
  if (p < plow) {
    const q = Math.sqrt(-2 * Math.log(p));
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  if (p > 1 - plow) {
    const q = Math.sqrt(-2 * Math.log(1 - p));
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  const q = p - 0.5;
  const r = q * q;
  return ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
}

interface Metrics extends CoreMetrics {
  historicalVar: number;
  parametricVar: number;
}

function combineVar(hist: number, param: number, method: VarMethod): number {
  switch (method) {
    case "historical":
      return hist;
    case "parametric":
      return param;
    case "average":
      return (hist + param) / 2;
    case "max":
      return Math.max(hist, param);
  }
}

function calcMetrics(port: Float64Array, rf: number, conf: number, z: number, method: VarMethod): Metrics {
  const m = mean(port);
  const sd = std(port, m);
  const annualReturn = m * TRADING_DAYS;
  const annualVol = sd * Math.sqrt(TRADING_DAYS);
  const historicalVar = -quantile(port, 1 - conf);
  const parametricVar = -(m - z * sd);
  const varValue = combineVar(historicalVar, parametricVar, method);
  // CVaR = ค่าเฉลี่ยของวันที่ขาดทุนเกิน VaR ของวิธีที่เลือก
  let tailSum = 0;
  let tailN = 0;
  for (let i = 0; i < port.length; i++) {
    if (port[i] <= -varValue) {
      tailSum += port[i];
      tailN++;
    }
  }
  return {
    annualReturn,
    annualVol,
    sharpe: annualVol > 0 ? (annualReturn - rf) / annualVol : null,
    var: varValue,
    historicalVar,
    parametricVar,
    cvar: tailN > 0 ? -(tailSum / tailN) : varValue,
  };
}

const core = (m: Metrics): CoreMetrics => ({
  annualReturn: m.annualReturn,
  annualVol: m.annualVol,
  sharpe: m.sharpe,
  var: m.var,
  cvar: m.cvar,
});

// ---------------------------------------------------------------- โครงสร้างพอร์ต

/**
 * log return รายวันของพอร์ต (ปรับน้ำหนักทุกวัน) ในช่วง [from, to)
 * = ln(1 + Σ น้ำหนัก x (e^r - 1)) : แปลงเป็น simple ถ่วงน้ำหนัก แล้วแปลงกลับเป็น log
 */
function portfolioSeries(cols: Float64Array[], idx: number[], w: number[], from: number, to: number): Float64Array {
  const n = to - from;
  const out = new Float64Array(n);
  for (let j = 0; j < idx.length; j++) {
    const c = cols[idx[j]];
    const wj = w[j];
    if (wj === 0) continue;
    for (let t = 0; t < n; t++) out[t] += wj * Math.expm1(c[from + t]);
  }
  for (let t = 0; t < n; t++) out[t] = Math.log1p(out[t]);
  return out;
}

/** เงินที่เสียจริงเมื่อขาดทุนเท่ากับ VaR หน่วย log: (1 - e^(-VaR)) x เงินลงทุน */
function lossAmount(logVar: number, amount: number): number {
  return -Math.expm1(-logVar) * amount;
}

function* combinations(n: number, k: number): Generator<number[]> {
  const idx = Array.from({ length: k }, (_, i) => i);
  while (true) {
    yield idx.slice();
    let i = k - 1;
    while (i >= 0 && idx[i] === n - k + i) i--;
    if (i < 0) return;
    idx[i]++;
    for (let j = i + 1; j < k; j++) idx[j] = idx[j - 1] + 1;
  }
}

/** ทุกชุดน้ำหนักบนกริด (หน่วยเป็นจำนวนเต็ม) ที่รวมกัน = units */
function weightGrid(k: number, units: number, minU: number, maxU: number): number[][] {
  const out: number[][] = [];
  const cur: number[] = [];
  const rec = (left: number, slots: number): void => {
    if (slots === 1) {
      if (left >= minU && left <= maxU) out.push([...cur, left]);
      if (out.length > 200000) throw new Error("ตารางน้ำหนักใหญ่เกินไป ลองเพิ่มขั้นน้ำหนัก (step)");
      return;
    }
    for (let u = minU; u <= Math.min(maxU, left); u++) {
      cur.push(u);
      rec(left - u, slots - 1);
      cur.pop();
    }
  };
  rec(units, k);
  return out.map((r) => r.map((u) => u / units));
}

function drawdownOf(port: Float64Array): { series: number[]; max: number; recoveryDays: number | null } {
  const value = [1];
  for (let i = 0; i < port.length; i++) value.push(value[i] * Math.exp(port[i]));
  const series: number[] = [];
  const peaks: number[] = [];
  let peak = -Infinity;
  let minDd = Infinity;
  let trough = 0;
  for (let i = 0; i < value.length; i++) {
    peak = Math.max(peak, value[i]);
    peaks.push(peak);
    const dd = value[i] / peak - 1;
    series.push(dd);
    if (dd < minDd) {
      minDd = dd;
      trough = i;
    }
  }
  let recoveryDays: number | null = null;
  for (let i = trough; i < value.length; i++) {
    if (value[i] >= peaks[trough]) {
      recoveryDays = i - trough;
      break;
    }
  }
  return { series, max: minDd, recoveryDays };
}

function prevBusinessDay(date: string): string {
  const d = new Date(date + "T00:00:00Z");
  do {
    d.setUTCDate(d.getUTCDate() - 1);
  } while (d.getUTCDay() === 0 || d.getUTCDay() === 6);
  return d.toISOString().slice(0, 10);
}

function correlationMatrix(cols: Float64Array[]): number[][] {
  const means = cols.map((c) => mean(c));
  const sds = cols.map((c, i) => std(c, means[i]));
  const n = cols[0].length;
  return cols.map((a, i) =>
    cols.map((b, j) => {
      if (i === j) return 1;
      if (!(sds[i] > 0) || !(sds[j] > 0)) return NaN;
      let s = 0;
      for (let t = 0; t < n; t++) s += (a[t] - means[i]) * (b[t] - means[j]);
      return s / (n - 1) / (sds[i] * sds[j]);
    }),
  );
}

// ---------------------------------------------------------------- ฟังก์ชันหลัก

export function analyze(data: ReturnsData, input: Settings): AnalysisResult {
  const s: Required<Settings> = {
    minWeight: 0.1,
    step: 0.1,
    groupSize: 4,
    trainRatio: 0.7,
    riskFree: 0.02,
    varMethod: "historical",
    topN: 10,
    minSharpe: 0.8,
    maxDrawdownLimit: 0.15,
    ...input,
  };
  const warnings: string[] = [];
  const nStocks = data.stocks.length;
  // ถ้าไม่ระบุขั้นน้ำหนัก และเพดานไม่ลงตัวกับ 10% (เช่น 25%, 35%) ใช้ขั้น 5%
  if (input.step === undefined && Math.abs(s.maxWeight * 10 - Math.round(s.maxWeight * 10)) > 1e-9) s.step = 0.05;
  let k = s.groupSize;

  // ---- ตรวจค่าที่ผู้ใช้กรอก ----
  if (!["historical", "parametric", "average", "max"].includes(s.varMethod)) throw new Error("วิธี VaR ไม่ถูกต้อง");
  if (!Number.isFinite(s.amount) || s.amount <= 0) throw new Error("เงินลงทุนต้องเป็นจำนวนบวกที่มีค่าจำกัด");
  if (!Number.isFinite(s.confidence) || !(s.confidence >= 0.8 && s.confidence <= 0.999))
    throw new Error("ระดับ VaR ต้องอยู่ระหว่าง 80% ถึง 99.9%");
  if (!Number.isFinite(s.step) || !(s.step >= 0.01 && s.step <= 0.5))
    throw new Error("ขั้นของน้ำหนักต้องอยู่ระหว่าง 1% ถึง 50%");
  if (Math.abs(1 / s.step - Math.round(1 / s.step)) > 1e-9)
    throw new Error("ขั้นของน้ำหนัก (step) ต้องหาร 100% ลงตัว เช่น 1%, 2%, 5%, 10%");
  if (!Number.isFinite(s.minWeight) || s.minWeight < 0 || s.minWeight > 1)
    throw new Error("น้ำหนักต่ำสุดต่อหุ้นต้องอยู่ระหว่าง 0% ถึง 100%");
  if (!Number.isFinite(s.maxWeight) || s.maxWeight <= 0 || s.maxWeight > 1 || s.maxWeight < s.minWeight)
    throw new Error("น้ำหนักสูงสุดต่อหุ้นต้องมากกว่า 0 และไม่น้อยกว่าน้ำหนักต่ำสุด");
  if (!Number.isFinite(s.trainRatio) || s.trainRatio <= 0 || s.trainRatio >= 1)
    throw new Error("สัดส่วนข้อมูล train (trainRatio) ต้องอยู่ระหว่าง 0 ถึง 1");
  if (!Number.isFinite(s.riskFree)) throw new Error("อัตราดอกเบี้ยปลอดความเสี่ยงต้องเป็นตัวเลขจำกัด");
  if (!Number.isInteger(s.topN) || s.topN < 1)
    throw new Error("จำนวนอันดับที่แสดง (topN) ต้องเป็นจำนวนเต็มตั้งแต่ 1 ขึ้นไป");
  if (!Number.isFinite(s.minSharpe) || !Number.isFinite(s.maxDrawdownLimit) || s.maxDrawdownLimit <= 0)
    throw new Error("เกณฑ์ backtest (minSharpe / maxDrawdownLimit) ไม่ถูกต้อง");
  if (!Number.isInteger(k) || k < 2 || k > nStocks)
    throw new Error(`จำนวนหุ้นในพอร์ตต้องเป็นจำนวนเต็มระหว่าง 2 ถึง ${nStocks}`);
  if (data.dates.length !== data.returns.length)
    throw new Error("จำนวนวันที่และจำนวนแถวผลตอบแทนไม่ตรงกัน");
  const units = Math.round(1 / s.step);
  const minU = Math.max(0, Math.ceil(s.minWeight / s.step - 1e-9));
  const maxU = Math.floor(s.maxWeight / s.step + 1e-9);
  // เพดานต่ำ (เช่น 20%) พอร์ต 4 ตัวรวมไม่ถึง 100% -> เพิ่มจำนวนหุ้นอัตโนมัติ
  if (input.groupSize === undefined && maxU * k < units) {
    const before = k;
    while (k < nStocks && maxU * k < units) k++;
    if (maxU * k >= units) warnings.push(`เพดานน้ำหนัก ${(maxU * s.step * 100).toFixed(0)}% ต่อหุ้น ต้องถือ ${k} หุ้นขึ้นไป จึงเลือกพอร์ต ${k} หุ้นแทน ${before} หุ้น`);
    s.groupSize = k;
  }
  if (maxU * k < units) {
    throw new Error(`น้ำหนักสูงสุดต่อหุ้นต้องไม่ต่ำกว่า ${Math.ceil(100 / k)}% (พอร์ต ${k} ตัวต้องรวมกันได้ 100%)`);
  }
  if (minU * k > units) throw new Error("น้ำหนักต่ำสุดต่อหุ้นสูงเกินไป");
  const effectiveMaxWeight = maxU / units;
  if (Math.abs(maxU * s.step - s.maxWeight) > 1e-9) {
    warnings.push(`น้ำหนักสูงสุดถูกปัดลงเป็น ${(maxU * s.step * 100).toFixed(0)}% ให้ตรงขั้นน้ำหนัก ${(s.step * 100).toFixed(0)}%`);
  }

  // ---- เตรียมข้อมูล: ตัดวันที่มี return ไม่ครบทุกหุ้น ----
  const keep: number[] = [];
  for (let t = 0; t < data.dates.length; t++) {
    const row = data.returns[t];
    let ok = true;
    for (let j = 0; j < nStocks; j++) {
      const v = row[j];
      if (v === null || v === undefined || !Number.isFinite(v)) {
        ok = false;
        break;
      }
    }
    if (ok) keep.push(t);
  }
  const n = keep.length;
  if (n < 60) throw new Error("ข้อมูลน้อยเกินไป (ต้องมีอย่างน้อย 60 วันที่มี return ครบทุกหุ้น)");
  const dates = keep.map((t) => data.dates[t]);
  const cols = data.stocks.map((_, j) => Float64Array.from(keep, (t) => data.returns[t][j] as number));
  const split = Math.floor(n * s.trainRatio);
  const testN = n - split;
  if (split < 2 || testN < 2) throw new Error("ช่วง train และ test ต้องมีข้อมูลอย่างน้อยอย่างละ 2 วัน");
  if (testN < 30) warnings.push("ช่วง test สั้นกว่า 30 วัน ผล backtest ไม่น่าเชื่อถือ");
  if (testN < 60) warnings.push("ช่วง test สั้น ผลผ่าน/ไม่ผ่านอาจแกว่งง่าย");

  // VaR รายหุ้น ใช้ข้อมูลที่มีของแต่ละตัว (เหมือนตารางใน historical_var.csv)
  const stockVar = data.stocks.map((stock, j) => {
    const vals: number[] = [];
    for (let t = 0; t < data.dates.length; t++) {
      const v = data.returns[t][j];
      if (v !== null && v !== undefined && Number.isFinite(v)) vals.push(v);
    }
    return {
      stock,
      var95: vals.length > 0 ? -quantile(vals, 0.05) : NaN,
      var99: vals.length > 0 ? -quantile(vals, 0.01) : NaN,
    };
  });

  // ---- grid search บนช่วง train ----
  const z = normInv(s.confidence);
  const grid = weightGrid(k, units, minU, maxU);
  if (grid.length === 0) throw new Error("ไม่มีชุดน้ำหนักที่เข้าเงื่อนไข ลองปรับน้ำหนักสูงสุด");

  interface Candidate {
    combo: number[];
    w: number[];
    m: Metrics;
    order: number;
  }
  const cands: Candidate[] = [];
  let order = 0;
  for (const combo of combinations(nStocks, k)) {
    for (const w of grid) {
      const port = portfolioSeries(cols, combo, w, 0, split);
      cands.push({ combo, w, m: calcMetrics(port, s.riskFree, s.confidence, z, s.varMethod), order: order++ });
    }
  }
  const sortKey = (m: Metrics): number => {
    switch (s.goal) {
      case "sharpe":
        return -(m.sharpe ?? -Infinity);
      case "min_vol":
        return m.annualVol;
      case "min_var":
        return m.var;
      case "max_return":
        return -m.annualReturn;
    }
  };
  cands.sort((a, b) => sortKey(a.m) - sortKey(b.m) || a.order - b.order);
  const top = cands.slice(0, s.topN);

  const fullWeights = (c: Candidate): number[] => {
    const full = new Array<number>(nStocks).fill(0);
    c.combo.forEach((idx, i) => (full[idx] = c.w[i]));
    return full;
  };
  const allIdx = data.stocks.map((_, i) => i);
  const weightRecord = (full: number[]): Record<string, number> => {
    const rec: Record<string, number> = {};
    full.forEach((w, i) => {
      if (w > 0) rec[data.stocks[i]] = w;
    });
    return rec;
  };

  const ranking: RankingRow[] = top.map((c, i) => {
    const w = c.w;
    return {
      rank: i + 1,
      stocks: c.combo.map((j) => data.stocks[j]),
      weights: weightRecord(fullWeights(c)),
      train: core(c.m),
      test: core(calcMetrics(portfolioSeries(cols, c.combo, w, split, n), s.riskFree, s.confidence, z, s.varMethod)),
      selected: i === 0,
    };
  });

  // ---- พอร์ตที่เลือก (อันดับ 1) ----
  const best = top[0];
  const bestFull = fullWeights(best);
  const equalW = new Array<number>(nStocks).fill(1 / nStocks);
  const portAll = portfolioSeries(cols, allIdx, bestFull, 0, n);
  const equalAll = portfolioSeries(cols, allIdx, equalW, 0, n);
  const ov = calcMetrics(portAll, s.riskFree, s.confidence, z, s.varMethod);
  const eq = calcMetrics(equalAll, s.riskFree, s.confidence, z, s.varMethod);
  const stockTable = data.stocks
    .map((stock, j) => {
      const m = mean(cols[j]);
      const sd = std(cols[j], m);
      const annualReturn = m * TRADING_DAYS;
      const annualVol = sd * Math.sqrt(TRADING_DAYS);
      return {
        stock,
        annualReturn,
        annualVol,
        sharpe: annualVol > 0 ? (annualReturn - s.riskFree) / annualVol : null,
        weight: bestFull[j],
        selected: bestFull[j] > 0,
      };
    })
    .sort((a, b) => (b.sharpe ?? -Infinity) - (a.sharpe ?? -Infinity))
    .map((r, i) => ({ rank: i + 1, ...r }));

  const chart: AnalysisResult["chart"] = [{ date: prevBusinessDay(dates[0]), portfolio: s.amount, equalWeight: s.amount }];
  let vp = 1;
  let ve = 1;
  for (let t = 0; t < n; t++) {
    vp *= Math.exp(portAll[t]);
    ve *= Math.exp(equalAll[t]);
    chart.push({ date: dates[t], portfolio: s.amount * vp, equalWeight: s.amount * ve });
  }
  const totalReturn = vp - 1;

  // ---- ฮิสโตแกรมของ log return รายวันของพอร์ต (หน่วย %) ----
  const BINS = 20;
  let lo = Infinity;
  let hi = -Infinity;
  for (let t = 0; t < n; t++) {
    const v = portAll[t] * 100;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  const width = (hi - lo) / BINS || 1;
  const counts = new Array<number>(BINS).fill(0);
  for (let t = 0; t < n; t++) {
    counts[Math.min(BINS - 1, Math.floor((portAll[t] * 100 - lo) / width))]++;
  }
  const bins = counts.map((count, i) => ({ fromPct: lo + i * width, toPct: lo + (i + 1) * width, count }));

  // ---- backtest out-of-sample: น้ำหนักและ VaR จาก train ทดสอบกับ test ----
  const pTrain = portfolioSeries(cols, allIdx, bestFull, 0, split);
  const pTest = portfolioSeries(cols, allIdx, bestFull, split, n);
  const eTest = portfolioSeries(cols, allIdx, equalW, split, n);
  const mTrain = mean(pTrain);
  const varTrain = combineVar(-quantile(pTrain, 1 - s.confidence), -(mTrain - z * std(pTrain, mTrain)), s.varMethod);
  let breaches = 0;
  for (let t = 0; t < pTest.length; t++) if (pTest[t] < -varTrain) breaches++;
  const prob = 1 - s.confidence;
  const expected = testN * prob;
  const breachLimit = Math.ceil(expected + 2 * Math.sqrt(testN * prob * (1 - prob)));
  const dd = drawdownOf(pTest);
  const tm = calcMetrics(pTest, s.riskFree, s.confidence, z, s.varMethod);
  let vt = 1;
  let et = 1;
  for (let t = 0; t < pTest.length; t++) {
    vt *= Math.exp(pTest[t]);
    et *= Math.exp(eTest[t]);
  }
  const vsBenchmark = vt - et;
  const criteria: BacktestCriterion[] = [
    { name: "Sharpe Ratio", rule: `> ${s.minSharpe.toFixed(2)}`, value: tm.sharpe, passed: tm.sharpe !== null && tm.sharpe > s.minSharpe },
    { name: "Max Drawdown", rule: `< ${(s.maxDrawdownLimit * 100).toFixed(1)}%`, value: dd.max, passed: -dd.max < s.maxDrawdownLimit },
    { name: "วันที่ขาดทุนเกิน VaR", rule: `<= ${breachLimit} วัน`, value: breaches, passed: breaches <= breachLimit },
    { name: "เทียบกับ Benchmark (ถือเท่ากันทุกหุ้น)", rule: "ชนะ", value: vsBenchmark, passed: vsBenchmark > 0 },
  ];
  const testDates = dates.slice(split);
  const ddDates = [prevBusinessDay(testDates[0]), ...testDates];

  return {
    settings: s,
    effectiveMaxWeight,
    warnings,
    period: {
      start: dates[0],
      end: dates[n - 1],
      tradingDays: n,
      trainDays: split,
      testDays: testN,
      testStart: testDates[0],
      droppedRows: data.dates.length - n,
    },
    weights: weightRecord(bestFull),
    allocation: Object.entries(weightRecord(bestFull)).map(([stock, weight]) => ({ stock, weight })),
    overview: {
      totalReturn,
      currentValue: s.amount * (1 + totalReturn),
      annualReturn: ov.annualReturn,
      annualVol: ov.annualVol,
      sharpe: ov.sharpe,
      var: ov.var,
      varAmount: lossAmount(ov.var, s.amount),
      historicalVar: ov.historicalVar,
      historicalVarAmount: lossAmount(ov.historicalVar, s.amount),
      parametricVar: ov.parametricVar,
      parametricVarAmount: lossAmount(ov.parametricVar, s.amount),
      cvar: ov.cvar,
      maxDrawdown: drawdownOf(portAll).max,
      benchmarkTotalReturn: ve - 1,
      benchmarkAnnualReturn: eq.annualReturn,
      benchmarkAnnualVol: eq.annualVol,
      benchmarkSharpe: eq.sharpe,
      profit: s.amount * totalReturn,
      outperformance: totalReturn - (ve - 1),
      volDiffVsBenchmark: ov.annualVol - eq.annualVol,
      note: "ภาพรวมใช้ข้อมูลทั้งช่วง (in-sample) น้ำหนักเลือกจากช่วง train ส่วน backtest เป็น out-of-sample",
    },
    chart,
    ranking,
    stockTable,
    correlation: { stocks: data.stocks, matrix: correlationMatrix(cols) },
    stockVar,
    varChart: { bins, historicalVar: ov.historicalVar, parametricVar: ov.parametricVar, chosenVar: ov.var, method: s.varMethod },
    backtest: {
      start: testDates[0],
      end: testDates[testDates.length - 1],
      tradingDays: testN,
      varUsed: varTrain,
      varBreaches: breaches,
      expectedBreaches: expected,
      breachLimit,
      maxDrawdown: dd.max,
      recoveryDays: dd.recoveryDays,
      sharpe: tm.sharpe,
      vsBenchmark,
      drawdown: dd.series.map((v, i) => ({ date: ddDates[i], drawdown: v })),
      criteria,
      allPassed: criteria.every((c) => c.passed),
    },
  };
}
