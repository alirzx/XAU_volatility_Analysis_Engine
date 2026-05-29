from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, Iterable, List, Optional

from src.market_data.schemas import NormalizedCandle
from src.streaming.freshness import FreshnessPolicy, timeframe_minutes, utc_now


@dataclass
class TimeframeValidation:
    timeframe: str
    status: str
    reason: Optional[str]
    count: int
    required: int
    latest_timestamp: Optional[str]
    fresh: bool
    details: Dict


class CandleBuffer:
    def __init__(self, policy: FreshnessPolicy):
        self.policy = policy
        self._candles: Dict[str, Dict[str, List[NormalizedCandle]]] = defaultdict(dict)

    def update(
        self,
        symbol: str,
        timeframe: str,
        candles: Iterable[NormalizedCandle],
    ) -> None:
        normalized = list(candles)
        for candle in normalized:
            self._validate_candle(candle)

        existing = self._candles[symbol].get(timeframe, [])
        by_timestamp = {c.timestamp: c for c in existing}
        for candle in normalized:
            by_timestamp[candle.timestamp] = candle

        ordered = sorted(by_timestamp.values(), key=lambda c: c.timestamp)
        retention = self.policy.for_timeframe(timeframe).retention_candles
        self._candles[symbol][timeframe] = ordered[-retention:]

    def status(
        self,
        symbol: Optional[str] = None,
        required: Optional[Dict[str, int]] = None,
        now: Optional[datetime] = None,
    ) -> Dict:
        symbols = [symbol] if symbol else sorted(self._candles.keys())
        return {
            "symbols": {
                sym: {
                    "symbol": sym,
                    "timeframes": {
                        timeframe: self.validate_timeframe(
                            sym,
                            timeframe,
                            required=(required or {}).get(timeframe, 1),
                            now=now,
                        ).__dict__
                        for timeframe in sorted(self._candles.get(sym, {}).keys())
                    },
                }
                for sym in symbols
                if sym in self._candles
            }
        }

    def validate_required(
        self,
        symbol: str,
        required: Dict[str, int],
        now: Optional[datetime] = None,
    ) -> Dict[str, TimeframeValidation]:
        return {
            timeframe: self.validate_timeframe(symbol, timeframe, count, now=now)
            for timeframe, count in required.items()
        }

    def validate_timeframe(
        self,
        symbol: str,
        timeframe: str,
        required: int,
        now: Optional[datetime] = None,
    ) -> TimeframeValidation:
        now = self._ensure_aware(now or utc_now())
        candles = self._candles.get(symbol, {}).get(timeframe)

        if candles is None:
            return self._validation(
                timeframe,
                "rejected",
                "missing_timeframe",
                0,
                required,
                None,
                False,
                {},
            )

        if len(candles) < required:
            return self._validation(
                timeframe,
                "rejected",
                "not_enough_candles",
                len(candles),
                required,
                self._latest_iso(candles),
                False,
                {"minimum_required": required},
            )

        timestamps = [self._ensure_aware(c.timestamp) for c in candles]
        if timestamps != sorted(timestamps):
            return self._validation(
                timeframe,
                "rejected",
                "timestamps_not_monotonic",
                len(candles),
                required,
                self._latest_iso(candles),
                False,
                {},
            )

        if len(set(timestamps)) != len(timestamps):
            return self._validation(
                timeframe,
                "rejected",
                "duplicate_timestamps",
                len(candles),
                required,
                self._latest_iso(candles),
                False,
                {},
            )

        for candle in candles:
            error = self._candle_error(candle)
            if error:
                return self._validation(
                    timeframe,
                    "rejected",
                    error,
                    len(candles),
                    required,
                    self._latest_iso(candles),
                    False,
                    {"timestamp": candle.timestamp.isoformat()},
                )

        latest = timestamps[-1]
        policy = self.policy.for_timeframe(timeframe)
        age_minutes = (now - latest).total_seconds() / 60.0
        if age_minutes > policy.max_staleness_minutes:
            return self._validation(
                timeframe,
                "rejected",
                "stale_market_data",
                len(candles),
                required,
                latest.isoformat(),
                False,
                {
                    "latest_timestamp": latest.isoformat(),
                    "max_staleness_minutes": policy.max_staleness_minutes,
                    "age_minutes": round(age_minutes, 3),
                },
            )

        close_time = latest + timedelta(minutes=timeframe_minutes(timeframe))
        if close_time > now:
            return self._validation(
                timeframe,
                "rejected",
                "incomplete_latest_candle",
                len(candles),
                required,
                latest.isoformat(),
                False,
                {
                    "latest_timestamp": latest.isoformat(),
                    "expected_close_time": close_time.isoformat(),
                },
            )

        return self._validation(
            timeframe,
            "ready",
            None,
            len(candles),
            required,
            latest.isoformat(),
            True,
            {"age_minutes": round(age_minutes, 3)},
        )

    def get_window(self, symbol: str, timeframe: str, count: int) -> List[NormalizedCandle]:
        candles = self._candles.get(symbol, {}).get(timeframe)
        if candles is None:
            raise KeyError(f"No candles buffered for {symbol} {timeframe}")
        return candles[-count:]

    def get_windows(self, symbol: str, required: Dict[str, int]) -> Dict[str, List[NormalizedCandle]]:
        return {
            timeframe: self.get_window(symbol, timeframe, count)
            for timeframe, count in required.items()
        }

    @staticmethod
    def _validation(
        timeframe: str,
        status: str,
        reason: Optional[str],
        count: int,
        required: int,
        latest_timestamp: Optional[str],
        fresh: bool,
        details: Dict,
    ) -> TimeframeValidation:
        return TimeframeValidation(
            timeframe=timeframe,
            status=status,
            reason=reason,
            count=count,
            required=required,
            latest_timestamp=latest_timestamp,
            fresh=fresh,
            details=details,
        )

    @staticmethod
    def _latest_iso(candles: List[NormalizedCandle]) -> Optional[str]:
        return candles[-1].timestamp.isoformat() if candles else None

    @staticmethod
    def _ensure_aware(value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    @classmethod
    def _validate_candle(cls, candle: NormalizedCandle) -> None:
        error = cls._candle_error(candle)
        if error:
            raise ValueError(f"Invalid candle {candle.symbol} {candle.timeframe}: {error}")

    @staticmethod
    def _candle_error(candle: NormalizedCandle) -> Optional[str]:
        if min(candle.open, candle.high, candle.low, candle.close) <= 0:
            return "zero_or_negative_price"
        if candle.volume is None or candle.volume < 0:
            return "missing_or_negative_volume"
        if candle.high < max(candle.open, candle.close, candle.low):
            return "invalid_ohlc_structure"
        if candle.low > min(candle.open, candle.close, candle.high):
            return "invalid_ohlc_structure"
        return None
