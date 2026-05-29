from abc import ABC, abstractmethod
from datetime import datetime
from typing import List

from src.market_data.schemas import NormalizedCandle


class MarketDataProvider(ABC):
    @abstractmethod
    def fetch_historical_candles(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
    ) -> List[NormalizedCandle]:
        raise NotImplementedError

    @abstractmethod
    def fetch_candles_between(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime,
    ) -> List[NormalizedCandle]:
        raise NotImplementedError

    @abstractmethod
    def latest_candle(
        self,
        symbol: str,
        timeframe: str,
    ) -> NormalizedCandle:
        raise NotImplementedError
