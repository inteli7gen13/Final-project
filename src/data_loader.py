"""Download adjusted stock prices, export daily log returns, and plot six stocks."""

# เตรียมข้อมูลราคาหุ้น

from itertools import combinations
from pathlib import Path
import argparse
import os

import numpy as np
import pandas as pd


stocks = ["JNJ", "DUK", "KO", "WM", "WMT", "KHC"]
groups = list(combinations(stocks, 4))
WINDOW_YEARS = 5  # ช่วงข้อมูลย้อนหลัง (ปี) นับจาก session ล่าสุดที่ปิดแล้ว
CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
REPORT_DIR = PROJECT_DIR / "reports"


def portable_path(path: Path) -> str:
    """Return a POSIX path relative to PROJECT_DIR when inside the repo, else the filename."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_DIR).as_posix()
    except ValueError:
        return resolved.name

# เลือกข้อมูล
def select_prices(data: pd.DataFrame) -> pd.DataFrame:
    """Accept wide closing prices or yfinance columns, preferring Adj Close.

    With auto_adjust=True, yfinance's Close is already adjusted.
    """
    if not isinstance(data.columns, pd.MultiIndex):
        return data.copy()
    for field in ("Adj Close", "Close"):
        for level in range(data.columns.nlevels):
            if field in data.columns.get_level_values(level):
                return data.xs(field, axis=1, level=level).copy()
    raise ValueError("Price data must contain Adj Close or Close columns.")

# จัดการข้อมูล ตรวจสอบ กันซ้ำ
def validate_prices(data: pd.DataFrame) -> pd.DataFrame:
    """Validate dates and six stocks; preserve missing prices as NaN.

    Calendar gaps (weekends/holidays) are allowed. Invalid dates, duplicate
    dates, nonnumeric, nonfinite, and nonpositive prices are rejected.
    """
    prices = select_prices(data)
    if prices.columns.has_duplicates:
        raise ValueError("Duplicate price columns are not allowed.")
    missing_stocks = [stock for stock in stocks if stock not in prices.columns]
    if missing_stocks:
        raise ValueError("Missing stock columns: " + ", ".join(missing_stocks))
    if prices.empty:
        raise ValueError("Price data is empty.")

    if "Date" in prices.columns:
        dates = pd.to_datetime(prices.pop("Date"), errors="coerce")
    else:
        if isinstance(prices.index, pd.RangeIndex) or pd.api.types.is_numeric_dtype(prices.index.dtype):
            raise ValueError("Provide a Date column or a date index.")
        dates = pd.to_datetime(prices.index, errors="coerce")
    dates = pd.DatetimeIndex(dates).normalize()
    if dates.isna().any():
        raise ValueError("Invalid or missing dates are not allowed.")
    if dates.has_duplicates:
        duplicates = dates[dates.duplicated(keep=False)].strftime("%Y-%m-%d").unique()
        raise ValueError("Duplicate dates: " + ", ".join(duplicates))
    if not dates.is_monotonic_increasing:
        raise ValueError("Dates must be in ascending order (oldest to newest).")

    prices = prices.loc[:, stocks].copy()
    prices.index = dates
    prices.index.name = "Date"
    for stock in stocks:
        original = prices[stock]
        numeric = pd.to_numeric(original, errors="coerce")
        invalid = original.notna() & (
            numeric.isna() | ~np.isfinite(numeric) | (numeric <= 0)
            | original.map(lambda value: isinstance(value, (bool, np.bool_)))
        )
        if invalid.any():
            bad_dates = prices.index[invalid].strftime("%Y-%m-%d")
            raise ValueError(
                f"Invalid prices for {stock} on {', '.join(bad_dates)}; "
                "prices must be finite positive numbers."
            )
        prices[stock] = numeric.astype(float)
    return prices


def find_missing_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Return every missing price as a Date/Stock row, including all-missing days."""
    return pd.DataFrame(
        [(date, stock) for date, row in prices.isna().iterrows()
         for stock in stocks if row[stock]],
        columns=["Date", "Stock"],
    )

# คำนวณและแสดงผล
def calculate_daily_returns(data: pd.DataFrame) -> pd.DataFrame:
    """Return daily log returns ln(P_t / P_{t-1}) with a Date index and six stock columns.

    Never fill or drop missing prices: shift(1) refers to the immediately
    preceding row, so either missing endpoint makes the return NaN.
    """
    prices = validate_prices(data)
    return np.log(prices.div(prices.shift(1)))


# แปลงหน่วย log <-> simple และรวมหุ้นเป็นพอร์ต
# log return บวกข้ามเวลาได้ แต่ "ถ่วงน้ำหนักข้ามหุ้น" ไม่ได้ จึงต้องแปลงเป็น simple ก่อน
def log_to_simple(log_returns):
    """Simple return R = e^r - 1 (expm1 keeps precision for small r)."""
    return np.expm1(log_returns)


def simple_to_log(simple_returns):
    """Log return r = ln(1 + R) (log1p keeps precision for small R)."""
    return np.log1p(simple_returns)


def portfolio_log_returns(log_returns, weights):
    """Daily portfolio log return ln(1 + sum_i w_i (e^{r_i} - 1)), rebalanced to w each day.

    log_returns: days x stocks (DataFrame or array). weights: one vector of
    length stocks, or a matrix of weight sets (sets x stocks). Returns days for
    a vector, days x sets for a matrix. A missing return of a used stock gives
    NaN, while missing returns of unused (zero-weight) stocks are ignored.
    """
    w = np.asarray(weights, dtype=float)
    if w.ndim not in (1, 2):
        raise ValueError("weights must be a vector or a matrix of weight sets.")
    if not np.isfinite(w).all() or (w < 0).any() or not np.allclose(w.sum(axis=-1), 1.0):
        raise ValueError("weights must be finite, nonnegative, and sum to 1.")
    values = np.asarray(log_returns, dtype=float)
    if values.shape[-1] != w.shape[-1]:
        raise ValueError("Number of weights must match the number of return columns.")
    simple = log_to_simple(values)
    # Prevent NaN * 0 from unused stocks from poisoning the portfolio return.
    if w.ndim == 1:
        active = w > 0
        port_simple = simple[..., active] @ w[active]
    else:
        missing = np.isnan(simple)
        safe_simple = np.where(missing, 0.0, simple)
        port_simple = safe_simple @ w.T
        used_missing = missing.astype(np.int8) @ (w > 0).astype(np.int8).T
        port_simple = np.where(used_missing > 0, np.nan, port_simple)
    result = simple_to_log(port_simple)
    if isinstance(log_returns, (pd.DataFrame, pd.Series)) and values.ndim == 2:
        if w.ndim == 1:
            return pd.Series(result, index=log_returns.index)
        return pd.DataFrame(result, index=log_returns.index)
    return result


def growth_from_log(log_returns, axis: int = 0):
    """Growth of 1 = exp(cumsum(r)); a missing return breaks the path from that day on."""
    if isinstance(log_returns, (pd.DataFrame, pd.Series)):
        return np.exp(log_returns.cumsum(axis=axis, skipna=False))
    return np.exp(np.cumsum(np.asarray(log_returns, dtype=float), axis=axis))

# กำหนดช่วงเวลาที่จะดึงข้อมูลมาใช้ ตามปฎิทัน USA
def select_market_window(prices, calendar, closed_sessions, years: int = WINDOW_YEARS):
    """Keep `years` calendar years (default WINDOW_YEARS) ending on the latest complete closed session.

    Reindex before calculating returns so a wholly missing trading day cannot
    turn a multi-day return into a daily return. Include one preceding session.
    """
    prices = validate_prices(prices).reindex(closed_sessions)
    prices.index.name = "Date"
    complete_dates = prices.index[prices.notna().all(axis=1)]
    if complete_dates.empty:
        unavailable = [stock for stock in stocks if prices[stock].isna().all()]
        raise RuntimeError(
            "No completed trading session has prices for all six stocks. "
            f"Stocks with no adjusted prices: {', '.join(unavailable) or 'none'}."
        )
    last_date = complete_dates[-1]
    window_start = last_date - pd.DateOffset(years=years)
    if window_start <= closed_sessions[0]:
        raise RuntimeError(f"Downloaded history is too short for {years} years plus a prior session.")
    window_sessions = calendar.sessions_in_range(window_start, last_date)
    prior_date = calendar.previous_session(window_sessions[0])
    selected = prices.loc[prior_date:last_date]
    # Include missing observations after the selected endpoint in the report.
    missing = find_missing_prices(prices.loc[prior_date:])
    return selected, missing

# ดึงข้อมูลจริงจาก Yahoo Finance
def download_adjusted_prices():
    """Download Yahoo Finance Adj Close for completed US trading sessions."""
    import exchange_calendars as xcals
    import yfinance as yf

    now = pd.Timestamp.now(tz="UTC")
    today = now.tz_convert("America/New_York").normalize().tz_localize(None)
    fetch_start = today - pd.DateOffset(years=WINDOW_YEARS) - pd.Timedelta(days=14)
    # These US listings share the NYSE/Nasdaq daily holiday schedule.
    calendar = xcals.get_calendar("XNYS", start=fetch_start, end=today)
    closed_sessions = calendar.schedule.index[calendar.schedule["close"] <= now]
    latest_closed = closed_sessions[-1]

    yf.set_tz_cache_location(str(PROJECT_DIR / ".cache" / "yfinance"))
    data = yf.download(
        stocks,
        start=fetch_start.strftime("%Y-%m-%d"),
        end=(latest_closed + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        interval="1d", auto_adjust=False, repair=False, keepna=True,
        ignore_tz=True, threads=False, progress=False, timeout=20,
    )
    if data is None or data.empty:
        raise RuntimeError("Yahoo Finance returned no price data. Check the download errors above.")
    if not isinstance(data.columns, pd.MultiIndex) or "Adj Close" not in data.columns.get_level_values(0):
        raise RuntimeError("Yahoo Finance did not return the required Adj Close field.")
    # Require adjusted prices explicitly in the live-data path.
    adjusted = data.xs("Adj Close", axis=1, level=0)
    prices, missing = select_market_window(adjusted, calendar, closed_sessions)
    return prices, missing, latest_closed

# คำนวณและแสดงผล
def build_export_table(daily_returns: pd.DataFrame) -> pd.DataFrame:
    """Interleave decimal log returns and numeric percentage-point columns (log return x 100)."""
    result = pd.DataFrame(index=daily_returns.index)
    for stock in stocks:
        result[f"{stock}_Return"] = daily_returns[stock]
        result[f"{stock}_Return_Pct"] = daily_returns[stock] * 100
    result.index.name = "Date"
    return result

# คำนวณและแสดงผล
def save_outputs(daily_returns: pd.DataFrame):
    """Write the numeric CSV and a six-panel percentage chart."""
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".cache" / "matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    table = build_export_table(daily_returns)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_DIR / "daily_returns.csv"
    png_path = REPORT_DIR / "daily_log_returns.png"

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(3, 2, figsize=(15, 10), sharex=True, layout="constrained")
    colors = ["#2563eb", "#7c3aed", "#059669", "#d97706", "#0891b2", "#db2777"]
    for ax, stock, color in zip(axes.flat, stocks, colors):
        ax.plot(daily_returns.index, daily_returns[stock], color=color, linewidth=0.8)
        ax.axhline(0, color="#475569", linewidth=0.8)
        ax.set_title(stock, loc="left", fontweight="bold")
        ax.set_ylabel("Daily log return (%)")
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    for ax in axes[-1]:
        ax.set_xlabel("Trading date")
    first, last = daily_returns.index[[0, -1]]
    fig.suptitle(
        f"Daily stock log returns ln(P_t / P_t-1) | {first:%d %b %Y} - {last:%d %b %Y}",
        fontsize=17, fontweight="bold",
    )
    # Render first so plotting errors cannot leave a newly written CSV alone.
    try:
        fig.savefig(png_path, dpi=160)
    finally:
        plt.close(fig)
    # Preserve numeric precision in both units. Missing returns are empty fields.
    table.to_csv(csv_path, encoding="utf-8-sig", date_format="%Y-%m-%d", float_format="%.12f")
    return table, csv_path, png_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prices", type=Path,
        help="Optional local price CSV. Without this option, download real adjusted prices.",
    )
    args = parser.parse_args()
    if args.prices is not None:
        prices = validate_prices(pd.read_csv(args.prices))
        missing = find_missing_prices(prices)
        daily_returns = calculate_daily_returns(prices)
        print("Source: local CSV", args.prices.resolve())
    else:
        try:
            prices, missing, latest_closed = download_adjusted_prices()
        except Exception as error:
            parser.exit(1, f"Real-price download failed: {error}\n")
        # Calculate with the baseline row, then remove only that extra row.
        daily_returns = calculate_daily_returns(prices).iloc[1:]
        print("Source: Yahoo Finance via yfinance, Adj Close (auto_adjust=False)")
        print(f"Latest completed US market session: {latest_closed:%Y-%m-%d}")
        print(f"Previous-session baseline: {prices.index[0]:%Y-%m-%d}")

    print(f"Return period: {daily_returns.index[0]:%Y-%m-%d} to {daily_returns.index[-1]:%Y-%m-%d}")
    print("Trading days:", len(daily_returns))
    print("Duplicate dates:", daily_returns.index.duplicated().sum())
    print("\nMissing prices (Date / Stock):")
    print("None" if missing.empty else missing.to_string(index=False))

    table, csv_path, png_path = save_outputs(daily_returns)
    print("\nCSV preview (first five rows):")
    print(table.head().to_csv(date_format="%Y-%m-%d", float_format="%.6f"))
    print("CSV:", csv_path)
    print("Chart:", png_path)
    print("4-of-6 stock groups:", len(groups))


if __name__ == "__main__":
    main()
