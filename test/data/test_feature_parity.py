import numpy as np
import pandas as pd

from src.api.schemas import Candle
from src.api.services.live_features import build_live_features
from src.features.momentum.returns import ReturnFeatures
from src.features.volatility.parkinson import ParkinsonVolatility
from src.features.volatility.realized_volatility import RealizedVolatilityFeatures


FEATURE_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "log_return",
    "rv_12",
    "std_12",
    "parkinson_12",
    "rv_24",
    "std_24",
    "parkinson_24",
    "rv_48",
    "std_48",
    "parkinson_48",
    "ret_1",
    "ret_3",
    "ret_6",
    "ret_12",
]


def _synthetic_candles(rows: int = 96):
    index = pd.date_range("2024-01-01", periods=rows, freq="5min", tz="UTC")
    close = 2000.0 + np.sin(np.arange(rows) / 5.0) * 4.0 + np.arange(rows) * 0.05
    open_ = close - 0.2
    high = close + 0.8
    low = close - 0.9
    volume = 1000.0 + np.arange(rows)

    return [
        Candle(
            timestamp=ts.isoformat(),
            open=float(o),
            high=float(h),
            low=float(l),
            close=float(c),
            volume=float(v),
        )
        for ts, o, h, l, c, v in zip(index, open_, high, low, close, volume)
    ]


def test_live_feature_builder_matches_offline_formula_stack():
    candles = _synthetic_candles()
    live = build_live_features(candles, FEATURE_COLUMNS)

    df = pd.DataFrame(
        [
            c.model_dump() if hasattr(c, "model_dump") else c.dict()
            for c in candles
        ]
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.set_index("timestamp")

    returns = RealizedVolatilityFeatures.log_returns(df)
    df["log_return"] = returns

    for window in [12, 24, 48]:
        df[f"rv_{window}"] = RealizedVolatilityFeatures.rolling_realized_volatility(
            returns,
            window,
        )
        df[f"std_{window}"] = RealizedVolatilityFeatures.rolling_std(
            returns,
            window,
        )
        df[f"parkinson_{window}"] = ParkinsonVolatility.compute(df, window)

    for period in [1, 3, 6, 12]:
        df[f"ret_{period}"] = ReturnFeatures.pct_return(df, period)

    offline = df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=FEATURE_COLUMNS
    )[FEATURE_COLUMNS]

    pd.testing.assert_frame_equal(live, offline)
