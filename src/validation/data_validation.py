# ============================================================
# XAUUSD VOLATILITY PROJECT
# DATA VALIDATION PIPELINE
# ============================================================

"""
PURPOSE
-------
Production-grade validation pipeline for:
- structural validation
- temporal validation
- OHLC integrity checks
- missing-data diagnostics
- causal consistency verification

OUTPUTS
-------
1. validation_report.txt
2. validation_summary.csv
3. missing_time_analysis.csv

NOTES
-----
This script DOES NOT:
- engineer features
- train models
- fill missing prices

This layer ONLY validates data integrity.
"""

# ============================================================
# IMPORTS
# ============================================================

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# CONFIG
# ============================================================

DATA_PATH = Path(
    r"D:\Soorin\AI_Trading_Platform\XAU_Volatility_Forecasting\data\interim\xauusd_validated.parquet"
)

SAVE_DIR = Path(
    r"D:\Soorin\XAU_Volatility_Forecasting\reports\validation"
)

SAVE_DIR.mkdir(parents=True, exist_ok=True)

TIMEFRAME = "1H"

# ============================================================
# LOGGING
# ============================================================

def log_section(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

# ============================================================
# LOAD DATA
# ============================================================

log_section("LOADING DATA")

df = pd.read_parquet(DATA_PATH)

print(f"SHAPE: {df.shape}")

# ============================================================
# DATETIME VALIDATION
# ============================================================

log_section("DATETIME VALIDATION")

if not isinstance(df.index, pd.DatetimeIndex):
    raise ValueError("Index must be DatetimeIndex")

print("INDEX TYPE: VALID")

print(f"START: {df.index.min()}")
print(f"END:   {df.index.max()}")

# timezone awareness
print(f"TIMEZONE: {df.index.tz}")

# monotonic check
is_sorted = df.index.is_monotonic_increasing
print(f"MONOTONIC: {is_sorted}")

# duplicates
duplicates = df.index.duplicated().sum()
print(f"DUPLICATES: {duplicates}")

# ============================================================
# OHLC VALIDATION
# ============================================================

log_section("OHLC VALIDATION")

OPEN = "open"
HIGH = "high"
LOW = "low"
CLOSE = "close"

# invalid high-low
invalid_hl = (df[HIGH] < df[LOW]).sum()

# invalid prices
invalid_prices = (
    (df[[OPEN, HIGH, LOW, CLOSE]] <= 0)
    .sum()
    .sum()
)

# NaNs
nan_count = (
    df[[OPEN, HIGH, LOW, CLOSE]]
    .isna()
    .sum()
    .sum()
)

print(f"INVALID HIGH/LOW: {invalid_hl}")
print(f"INVALID PRICES:   {invalid_prices}")
print(f"NAN VALUES:       {nan_count}")

# ============================================================
# TIME CONSISTENCY
# ============================================================

log_section("TIME CONSISTENCY")

full_index = pd.date_range(
    start=df.index.min(),
    end=df.index.max(),
    freq=TIMEFRAME,
    tz=df.index.tz
)

missing_times = full_index.difference(df.index)

print(f"EXPECTED HOURS: {len(full_index)}")
print(f"AVAILABLE HOURS: {len(df)}")
print(f"MISSING HOURS: {len(missing_times)}")

missing_ratio = len(missing_times) / len(full_index)

print(f"MISSING RATIO: {missing_ratio:.4%}")

# ============================================================
# GAP ANALYSIS
# ============================================================

log_section("GAP ANALYSIS")

time_diffs = df.index.to_series().diff()

gap_counts = (
    time_diffs.value_counts()
    .sort_index()
)

print(gap_counts.head(10))

# major gaps
large_gaps = time_diffs[time_diffs > pd.Timedelta(hours=3)]

print(f"\nLARGE GAPS (>3H): {len(large_gaps)}")

# ============================================================
# PRICE DISTRIBUTION CHECK
# ============================================================

log_section("PRICE DISTRIBUTION")

returns = np.log(df[CLOSE] / df[CLOSE].shift(1))

print(f"RETURN MEAN: {returns.mean()}")
print(f"RETURN STD:  {returns.std()}")

print(f"RETURN SKEW: {returns.skew()}")
print(f"RETURN KURT: {returns.kurtosis()}")

# ============================================================
# EXTREME MOVES
# ============================================================

log_section("EXTREME MOVE ANALYSIS")

zscore = (
    (returns - returns.mean())
    / returns.std()
)

extreme_moves = (np.abs(zscore) > 5).sum()

print(f"EXTREME RETURNS (>5 STD): {extreme_moves}")

# ============================================================
# SAVE REPORTS
# ============================================================

log_section("SAVING REPORTS")

summary = pd.DataFrame({
    "metric": [
        "rows",
        "columns",
        "missing_hours",
        "missing_ratio",
        "duplicates",
        "invalid_hl",
        "invalid_prices",
        "return_skew",
        "return_kurtosis",
        "extreme_returns"
    ],
    "value": [
        len(df),
        len(df.columns),
        len(missing_times),
        missing_ratio,
        duplicates,
        invalid_hl,
        invalid_prices,
        returns.skew(),
        returns.kurtosis(),
        extreme_moves
    ]
})

summary.to_csv(
    SAVE_DIR / "validation_summary.csv",
    index=False
)

missing_df = pd.DataFrame({
    "missing_timestamp": missing_times
})

missing_df.to_csv(
    SAVE_DIR / "missing_time_analysis.csv",
    index=False
)

with open(SAVE_DIR / "validation_report.txt", "w") as f:

    f.write("XAUUSD VALIDATION REPORT\n")
    f.write("=" * 50 + "\n\n")

    f.write(f"ROWS: {len(df)}\n")
    f.write(f"MISSING HOURS: {len(missing_times)}\n")
    f.write(f"MISSING RATIO: {missing_ratio:.4%}\n")
    f.write(f"DUPLICATES: {duplicates}\n")
    f.write(f"RETURN KURTOSIS: {returns.kurtosis()}\n")

print("VALIDATION REPORTS SAVED")

# ============================================================
# DONE
# ============================================================

log_section("VALIDATION COMPLETE")