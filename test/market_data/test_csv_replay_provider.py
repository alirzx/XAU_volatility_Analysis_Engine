from datetime import datetime, timezone

import pandas as pd

from src.market_data.csv_replay_provider import CSVReplayProvider


def test_csv_replay_provider_normalizes_candles(tmp_path):
    path = tmp_path / "xau_5m.csv"
    pd.DataFrame(
        {
            "date": [
                "2026-05-29T12:00:00Z",
                "2026-05-29T12:05:00Z",
                "2026-05-29T12:10:00Z",
            ],
            "open": [2340.0, 2341.0, 2342.0],
            "high": [2342.0, 2343.0, 2344.0],
            "low": [2339.0, 2340.0, 2341.0],
            "close": [2341.0, 2342.0, 2343.0],
            "volume": [100.0, 101.0, 102.0],
        }
    ).to_csv(path, index=False)

    provider = CSVReplayProvider({"5m": path})
    candles = provider.fetch_historical_candles("XAUUSD", "5m", limit=2)

    assert len(candles) == 2
    assert candles[0].symbol == "XAUUSD"
    assert candles[0].timeframe == "5m"
    assert candles[0].source == "csv_replay"
    assert candles[-1].close == 2343.0
    assert candles[-1].to_api_candle()["close"] == 2343.0


def test_csv_replay_provider_filters_between_dates(tmp_path):
    path = tmp_path / "xau_5m.csv"
    pd.DataFrame(
        {
            "timestamp": [
                "2026-05-29T12:00:00Z",
                "2026-05-29T12:05:00Z",
                "2026-05-29T12:10:00Z",
            ],
            "open": [1.0, 2.0, 3.0],
            "high": [2.0, 3.0, 4.0],
            "low": [0.5, 1.5, 2.5],
            "close": [1.5, 2.5, 3.5],
            "volume": [10.0, 11.0, 12.0],
        }
    ).to_csv(path, index=False)

    provider = CSVReplayProvider({"5m": path})
    candles = provider.fetch_candles_between(
        "XAUUSD",
        "5m",
        datetime(2026, 5, 29, 12, 5, tzinfo=timezone.utc),
        datetime(2026, 5, 29, 12, 10, tzinfo=timezone.utc),
    )

    assert len(candles) == 2
    assert candles[0].close == 2.5
    assert candles[1].close == 3.5
