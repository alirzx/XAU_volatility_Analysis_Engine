# ============================================================
# XAUUSD VOLATILITY PROJECT
# EDA + STATISTICAL DIAGNOSTICS
# ============================================================

"""
PURPOSE
-------
Research-grade exploratory analysis and statistical diagnostics.

This script performs:
- return distribution analysis
- volatility diagnostics
- stationarity testing
- autocorrelation analysis
- ARCH effect analysis
- volatility clustering visualization

OUTPUTS
-------
reports/eda/
    plots/
    statistics/
"""

# ============================================================
# IMPORTS
# ============================================================

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.graphics.tsaplots import plot_pacf

from statsmodels.tsa.stattools import adfuller

from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.diagnostic import het_arch

# ============================================================
# CONFIG
# ============================================================

DATA_PATH = Path(
    r"D:\Soorin\AI_Trading_Platform\XAU_Volatility_Forecasting\data\interim\xauusd_validated.parquet"
)

SAVE_DIR = Path(
    r"D:\Soorin\AI_Trading_Platform\XAU_Volatility_Forecasting\reports\eda"
)

PLOT_DIR = SAVE_DIR / "plots"
STAT_DIR = SAVE_DIR / "statistics"

PLOT_DIR.mkdir(parents=True, exist_ok=True)
STAT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# LOAD DATA
# ============================================================

print("\nLOADING DATA")

df = pd.read_parquet(DATA_PATH)

# ============================================================
# RETURNS
# ============================================================

print("\nRETURN ENGINEERING")

df["log_return"] = np.log(
    df["close"] / df["close"].shift(1)
)

df["realized_vol_24"] = (
    df["log_return"]
    .rolling(24)
    .std()
)

returns = df["log_return"].dropna()

# ============================================================
# RETURN DISTRIBUTION
# ============================================================

print("\nRETURN DISTRIBUTION")

stats_summary = {
    "mean": returns.mean(),
    "std": returns.std(),
    "skew": returns.skew(),
    "kurtosis": returns.kurtosis(),
    "min": returns.min(),
    "max": returns.max()
}

stats_df = pd.DataFrame(
    stats_summary.items(),
    columns=["metric", "value"]
)

stats_df.to_csv(
    STAT_DIR / "return_statistics.csv",
    index=False
)

print(stats_df)

# ============================================================
# HISTOGRAM
# ============================================================

plt.figure(figsize=(12, 6))

sns.histplot(
    returns,
    bins=200,
    kde=True
)

plt.title("XAUUSD Log Return Distribution")

plt.savefig(
    PLOT_DIR / "return_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# QQ STYLE FAT TAIL CHECK
# ============================================================

plt.figure(figsize=(12, 6))

returns.sort_values().reset_index(drop=True).plot()

plt.title("Sorted Returns (Tail Visualization)")

plt.savefig(
    PLOT_DIR / "tail_behavior.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# VOLATILITY CLUSTERING
# ============================================================

plt.figure(figsize=(16, 6))

df["realized_vol_24"].plot()

plt.title("24H Realized Volatility")

plt.savefig(
    PLOT_DIR / "realized_volatility.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# ACF RETURNS
# ============================================================

fig, ax = plt.subplots(figsize=(12, 6))

plot_acf(
    returns,
    lags=100,
    ax=ax
)

plt.title("ACF - Returns")

plt.savefig(
    PLOT_DIR / "acf_returns.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# ACF SQUARED RETURNS
# ============================================================

fig, ax = plt.subplots(figsize=(12, 6))

plot_acf(
    returns ** 2,
    lags=100,
    ax=ax
)

plt.title("ACF - Squared Returns")

plt.savefig(
    PLOT_DIR / "acf_squared_returns.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# PACF
# ============================================================

fig, ax = plt.subplots(figsize=(12, 6))

plot_pacf(
    returns,
    lags=50,
    ax=ax
)

plt.title("PACF - Returns")

plt.savefig(
    PLOT_DIR / "pacf_returns.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# ADF TEST
# ============================================================

print("\nADF TEST")

adf_result = adfuller(returns)

adf_df = pd.DataFrame({
    "metric": [
        "adf_statistic",
        "p_value",
        "lags_used",
        "observations"
    ],
    "value": [
        adf_result[0],
        adf_result[1],
        adf_result[2],
        adf_result[3]
    ]
})

adf_df.to_csv(
    STAT_DIR / "adf_test.csv",
    index=False
)

print(adf_df)

# ============================================================
# LJUNG-BOX TEST
# ============================================================

print("\nLJUNG-BOX TEST")

lb = acorr_ljungbox(
    returns,
    lags=[10, 20, 50],
    return_df=True
)

lb.to_csv(
    STAT_DIR / "ljung_box.csv"
)

print(lb)

# ============================================================
# ARCH EFFECT TEST
# ============================================================

print("\nARCH EFFECT TEST")

arch_test = het_arch(returns)

arch_df = pd.DataFrame({
    "metric": [
        "lm_stat",
        "lm_pvalue",
        "f_stat",
        "f_pvalue"
    ],
    "value": arch_test
})

arch_df.to_csv(
    STAT_DIR / "arch_effect_test.csv",
    index=False
)

print(arch_df)

# ============================================================
# ROLLING VOLATILITY REGIMES
# ============================================================

rolling_vol = (
    returns
    .rolling(24)
    .std()
)

q_low = rolling_vol.quantile(0.33)
q_high = rolling_vol.quantile(0.66)

regime = pd.cut(
    rolling_vol,
    bins=[-np.inf, q_low, q_high, np.inf],
    labels=["LOW", "MID", "HIGH"]
)

plt.figure(figsize=(16, 6))

rolling_vol.plot()

plt.title("Volatility Regime Structure")

plt.savefig(
    PLOT_DIR / "volatility_regimes.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# CORRELATION MATRIX
# ============================================================

features = [
    "log_return",
    "realized_vol_24"
]

corr = df[features].corr()

plt.figure(figsize=(8, 6))

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Matrix")

plt.savefig(
    PLOT_DIR / "correlation_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# SAVE FINAL SUMMARY
# ============================================================

summary = pd.DataFrame({
    "metric": [
        "rows",
        "features",
        "return_skew",
        "return_kurtosis",
        "adf_pvalue",
        "arch_pvalue"
    ],
    "value": [
        len(df),
        len(df.columns),
        returns.skew(),
        returns.kurtosis(),
        adf_result[1],
        arch_test[1]
    ]
})

summary.to_csv(
    STAT_DIR / "eda_summary.csv",
    index=False
)

# ============================================================
# COMPLETE
# ============================================================

print("\nEDA COMPLETE")
print(f"PLOTS SAVED TO: {PLOT_DIR}")
print(f"STATISTICS SAVED TO: {STAT_DIR}")