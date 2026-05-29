from datetime import datetime, timedelta, timezone

import pytest

from src.market_data.schemas import NormalizedCandle
from src.streaming.candle_buffer import CandleBuffer
from src.streaming.freshness import freshness_policy_from_mapping


def _policy():
    return freshness_policy_from_mapping(
        {
            "timeframes": {
                "5m": {
                    "max_staleness_minutes": 10,
                    "retention_candles": 5,
                }
            }
        }
    )


def _candle(timestamp, close=2000.0):
    return NormalizedCandle(
        timestamp=timestamp,
        open=close - 1.0,
        high=close + 2.0,
        low=close - 2.0,
        close=close,
        volume=100.0,
        symbol="XAUUSD",
        timeframe="5m",
        source="test",
    )


def test_buffer_deduplicates_sorts_and_retains_latest_candles():
    now = datetime(2026, 5, 29, 12, 20, tzinfo=timezone.utc)
    buffer = CandleBuffer(_policy())
    candles = [
        _candle(now - timedelta(minutes=15), close=2001),
        _candle(now - timedelta(minutes=25), close=1999),
        _candle(now - timedelta(minutes=20), close=2000),
        _candle(now - timedelta(minutes=15), close=2002),
        _candle(now - timedelta(minutes=30), close=1998),
        _candle(now - timedelta(minutes=35), close=1997),
    ]

    buffer.update("XAUUSD", "5m", candles)
    window = buffer.get_window("XAUUSD", "5m", 5)

    assert len(window) == 5
    assert [c.timestamp for c in window] == sorted(c.timestamp for c in window)
    assert window[-1].close == 2002


def test_buffer_rejects_stale_market_data():
    now = datetime(2026, 5, 29, 12, 30, tzinfo=timezone.utc)
    buffer = CandleBuffer(_policy())
    buffer.update(
        "XAUUSD",
        "5m",
        [_candle(now - timedelta(minutes=20))],
    )

    validation = buffer.validate_timeframe("XAUUSD", "5m", required=1, now=now)

    assert validation.status == "rejected"
    assert validation.reason == "stale_market_data"


def test_buffer_rejects_incomplete_latest_candle():
    now = datetime(2026, 5, 29, 12, 30, tzinfo=timezone.utc)
    buffer = CandleBuffer(_policy())
    buffer.update(
        "XAUUSD",
        "5m",
        [_candle(now - timedelta(minutes=3))],
    )

    validation = buffer.validate_timeframe("XAUUSD", "5m", required=1, now=now)

    assert validation.status == "rejected"
    assert validation.reason == "incomplete_latest_candle"


def test_buffer_rejects_invalid_ohlc_structure_on_update():
    now = datetime(2026, 5, 29, 12, 30, tzinfo=timezone.utc)
    invalid = NormalizedCandle(
        timestamp=now - timedelta(minutes=10),
        open=2000.0,
        high=1990.0,
        low=1989.0,
        close=2001.0,
        volume=100.0,
        symbol="XAUUSD",
        timeframe="5m",
        source="test",
    )
    buffer = CandleBuffer(_policy())

    with pytest.raises(ValueError, match="invalid_ohlc_structure"):
        buffer.update("XAUUSD", "5m", [invalid])
