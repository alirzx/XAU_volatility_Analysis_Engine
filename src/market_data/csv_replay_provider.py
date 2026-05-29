from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from src.market_data.base import MarketDataProvider
from src.market_data.schemas import NormalizedCandle


class CSVReplayProvider(MarketDataProvider):
    def __init__(
        self,
        csv_paths: Dict[str, str | Path],
        timestamp_column: str = "date",
        source: str = "csv_replay",
    ):
        self.csv_paths = {k: Path(v) for k, v in csv_paths.items()}
        self.timestamp_column = timestamp_column
        self.source = source
        self._cache: Dict[str, pd.DataFrame] = {}

    def fetch_historical_candles(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
    ) -> List[NormalizedCandle]:
        df = self._load_timeframe(timeframe)
        return self._to_candles(df.tail(limit), symbol, timeframe)

    def fetch_candles_between(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime,
    ) -> List[NormalizedCandle]:
        df = self._load_timeframe(timeframe)
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)

        if start_ts.tzinfo is None:
            start_ts = start_ts.tz_localize("UTC")
        else:
            start_ts = start_ts.tz_convert("UTC")

        if end_ts.tzinfo is None:
            end_ts = end_ts.tz_localize("UTC")
        else:
            end_ts = end_ts.tz_convert("UTC")

        sliced = df[(df.index >= start_ts) & (df.index <= end_ts)]
        return self._to_candles(sliced, symbol, timeframe)

    def latest_candle(self, symbol: str, timeframe: str) -> NormalizedCandle:
        candles = self.fetch_historical_candles(symbol, timeframe, limit=1)
        if not candles:
            raise ValueError(f"No candles available for timeframe={timeframe}")
        return candles[-1]

    def _load_timeframe(self, timeframe: str) -> pd.DataFrame:
        if timeframe in self._cache:
            return self._cache[timeframe]

        if timeframe not in self.csv_paths:
            raise KeyError(f"No CSV path configured for timeframe={timeframe}")

        path = self.csv_paths[timeframe]
        if not path.exists():
            raise FileNotFoundError(f"CSV replay file not found: {path}")

        df = pd.read_csv(path)
        timestamp_column = self._resolve_timestamp_column(df)
        df[timestamp_column] = pd.to_datetime(
            df[timestamp_column],
            utc=True,
            errors="coerce",
        )
        df = df.dropna(subset=[timestamp_column])
        df = df.sort_values(timestamp_column)
        df = df.drop_duplicates(subset=[timestamp_column], keep="last")
        df = df.set_index(timestamp_column)

        rename_map = {c: c.lower() for c in df.columns}
        df = df.rename(columns=rename_map)
        required = ["open", "high", "low", "close", "volume"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"CSV replay file missing columns: {missing}")

        for col in required:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=required)
        self._cache[timeframe] = df
        return df

    def _resolve_timestamp_column(self, df: pd.DataFrame) -> str:
        candidates = [
            self.timestamp_column,
            "timestamp",
            "datetime",
            "date",
            "time",
        ]
        lower_map = {col.lower(): col for col in df.columns}
        for candidate in candidates:
            if candidate.lower() in lower_map:
                return lower_map[candidate.lower()]
        raise ValueError(f"No timestamp column found. Tried: {candidates}")

    def _to_candles(
        self,
        df: pd.DataFrame,
        symbol: str,
        timeframe: str,
    ) -> List[NormalizedCandle]:
        candles = []
        for timestamp, row in df.iterrows():
            candles.append(
                NormalizedCandle(
                    timestamp=timestamp.to_pydatetime(),
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    volume=float(row["volume"]),
                    symbol=symbol,
                    timeframe=timeframe,
                    source=self.source,
                )
            )
        return candles
