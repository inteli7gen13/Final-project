"""One-time conversion of the saved simple-return CSV to log returns r = ln(1 + R).

Reads data/daily_returns.csv with load_daily_returns() (accepts YYYY-MM-DD and
D/M/YYYY), keeps the original bytes as data/daily_returns_simple.csv, then
rewrites daily_returns.csv (same column names, log values) and
reports/daily_log_returns.png. No prices are downloaded, so results stay
comparable with the previous simple-return run.

Refuses to run when the backup already exists, so the data cannot be
log-transformed twice by accident.
"""

import argparse
import shutil
from pathlib import Path

import numpy as np

from data_loader import DATA_DIR, save_outputs, simple_to_log, stocks
from historical_risk import load_daily_returns


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--returns", type=Path, default=DATA_DIR / "daily_returns.csv")
    parser.add_argument("--backup", type=Path, default=DATA_DIR / "daily_returns_simple.csv")
    args = parser.parse_args()

    if args.backup.exists():
        parser.exit(1, f"Backup {args.backup} already exists: the CSV looks converted already.\n")
    simple = load_daily_returns(args.returns)
    values = simple[stocks].to_numpy(dtype=float)
    if (values[np.isfinite(values)] <= -1).any():
        parser.exit(1, "Simple returns must be greater than -1 to take ln(1 + R).\n")

    shutil.copyfile(args.returns, args.backup)
    log_returns = simple_to_log(simple[stocks])
    if args.returns.resolve() == (DATA_DIR / "daily_returns.csv").resolve():
        _, csv_path, png_path = save_outputs(log_returns)
    else:
        from data_loader import build_export_table
        build_export_table(log_returns).to_csv(
            args.returns, encoding="utf-8-sig", date_format="%Y-%m-%d", float_format="%.12f")
        csv_path, png_path = args.returns, None

    print(f"Rows: {len(log_returns)} | {log_returns.index[0]:%Y-%m-%d} to {log_returns.index[-1]:%Y-%m-%d}")
    print(f"Missing values: {int(log_returns.isna().sum().sum())}")
    print("Backup of simple returns:", args.backup)
    print("Log returns:", csv_path)
    if png_path is not None:
        print("Chart:", png_path)


if __name__ == "__main__":
    main()
