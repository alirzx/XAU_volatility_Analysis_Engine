from datetime import timedelta
from typing import Iterable

import numpy as np
import pandas as pd

from src.market_data.schemas import NormalizedCandle
from src.storage.prediction_repository import _parse_datetime


def rebuild_log_relative_volatility_target(
    prediction_time: str,
    baseline_candles: Iterable[NormalizedCandle],
    future_candles: Iterable[NormalizedCandle],
) -> float:
    baseline_rv = _realized_volatility(baseline_candles)
    future_rv = _realized_volatility(future_candles)

    if baseline_rv <= 0 or future_rv <= 0:
        raise ValueError(
            "Cannot rebuild label because baseline or future realized volatility is non-positive"
        )

    return float(np.log(future_rv / baseline_rv))


def label_windows(prediction_time: str, horizon_minutes: int):
    timestamp = _parse_datetime(prediction_time)
    return {
        "baseline_start": timestamp - timedelta(minutes=horizon_minutes),
        "baseline_end": timestamp,
        "future_start": timestamp,
        "future_end": timestamp + timedelta(minutes=horizon_minutes),
    }


def _realized_volatility(candles: Iterable[NormalizedCandle]) -> float:
    rows = [
        {
            "timestamp": candle.timestamp,
            "close": candle.close,
        }
        for candle in candles
    ]
    if len(rows) < 2:
        raise ValueError("At least two candles are required to compute realized volatility")

    df = pd.DataFrame(rows).sort_values("timestamp")
    returns = np.log(df["close"] / df["close"].shift(1)).dropna()
    if returns.empty:
        raise ValueError("No valid returns available for realized volatility")
    return float(np.sqrt(np.sum(np.square(returns))))
