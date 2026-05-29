from datetime import datetime, timedelta, timezone

import pytest

from src.labeling.target_rebuilder import rebuild_log_relative_volatility_target
from src.market_data.schemas import NormalizedCandle


def _candles(start: datetime, closes):
    return [
        NormalizedCandle(
            timestamp=start + timedelta(minutes=5 * i),
            open=close,
            high=close + 1.0,
            low=close - 1.0,
            close=close,
            volume=100.0,
            symbol="XAUUSD",
            timeframe="5m",
            source="test",
        )
        for i, close in enumerate(closes)
    ]


def test_rebuild_log_relative_volatility_target_returns_ratio_log():
    start = datetime(2026, 5, 29, 12, 0, tzinfo=timezone.utc)
    baseline = _candles(start, [100.0, 101.0, 102.0, 103.0])
    future = _candles(start + timedelta(hours=4), [100.0, 102.0, 106.0, 111.0])

    target = rebuild_log_relative_volatility_target(
        prediction_time=start.isoformat(),
        baseline_candles=baseline,
        future_candles=future,
    )

    assert target > 0


def test_rebuild_target_requires_enough_candles():
    start = datetime(2026, 5, 29, 12, 0, tzinfo=timezone.utc)
    baseline = _candles(start, [100.0])
    future = _candles(start + timedelta(hours=4), [100.0, 101.0])

    with pytest.raises(ValueError, match="At least two candles"):
        rebuild_log_relative_volatility_target(
            prediction_time=start.isoformat(),
            baseline_candles=baseline,
            future_candles=future,
        )
