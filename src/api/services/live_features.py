from typing import Iterable, List

import numpy as np
import pandas as pd

from src.api.schemas import Candle
from src.features.momentum.returns import ReturnFeatures
from src.features.volatility.parkinson import ParkinsonVolatility
from src.features.volatility.realized_volatility import RealizedVolatilityFeatures


VOL_WINDOWS = [12, 24, 48]
RET_WINDOWS = [1, 3, 6, 12]


def minimum_raw_candles(required_feature_window: int) -> int:
    return max(VOL_WINDOWS) + required_feature_window


def candles_to_dataframe(candles: Iterable[Candle]) -> pd.DataFrame:
    rows = [
        {
            "timestamp": candle.timestamp.isoformat(),
            "open": candle.open,
            "high": candle.high,
            "low": candle.low,
            "close": candle.close,
            "volume": candle.volume,
        }
        for candle in candles
    ]

    if not rows:
        raise ValueError("No candles supplied")

    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"])

    if df.empty:
        raise ValueError("No valid candle timestamps supplied")

    df = df.sort_values("timestamp")
    df = df.drop_duplicates(subset=["timestamp"], keep="last")
    df = df.set_index("timestamp")

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df[["open", "high", "low", "close", "volume"]].isna().any().any():
        raise ValueError("Candles contain non-numeric OHLCV values")

    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")

    invalid_high = df["high"] < df[["open", "close", "low"]].max(axis=1)
    invalid_low = df["low"] > df[["open", "close", "high"]].min(axis=1)

    if (invalid_high | invalid_low).any():
        raise ValueError("Candles contain invalid OHLC structure")

    return df


def build_live_features(candles: Iterable[Candle], feature_columns: List[str]):
    df = candles_to_dataframe(candles)

    returns = RealizedVolatilityFeatures.log_returns(df)
    df["log_return"] = returns

    for window in VOL_WINDOWS:
        df[f"rv_{window}"] = (
            RealizedVolatilityFeatures.rolling_realized_volatility(
                returns,
                window,
            )
        )
        df[f"std_{window}"] = RealizedVolatilityFeatures.rolling_std(
            returns,
            window,
        )
        df[f"parkinson_{window}"] = ParkinsonVolatility.compute(df, window)

    for period in RET_WINDOWS:
        df[f"ret_{period}"] = ReturnFeatures.pct_return(df, period)

    missing = [col for col in feature_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Live feature builder missing columns: {missing}")

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=feature_columns)

    if df.empty:
        raise ValueError(
            "Not enough candle history to compute stable live features. "
            "Supply at least max_window + required_sequence_window candles."
        )

    return df[feature_columns]


def latest_feature_window(
    candles: Iterable[Candle],
    feature_columns: List[str],
    window: int,
    name: str,
):
    candles = list(candles)
    raw_count = len(candles)
    features = build_live_features(candles, feature_columns)
    minimum = minimum_raw_candles(window)

    if len(features) < window:
        raise ValueError(
            f"{name} does not contain enough history. "
            f"Received {raw_count} raw candles and produced {len(features)} stable "
            f"feature rows; model requires {window} stable rows. "
            f"Send at least {minimum} raw candles for this timeframe "
            f"(max rolling volatility window {max(VOL_WINDOWS)} + model window {window})."
        )

    return features.tail(window).to_numpy(np.float32), features.index[-1].isoformat()
