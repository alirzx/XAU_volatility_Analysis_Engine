from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Mapping

import yaml


TIMEFRAME_MINUTES = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "4h": 240,
    "1d": 1440,
}


@dataclass(frozen=True)
class TimeframeFreshnessPolicy:
    max_staleness_minutes: int
    retention_candles: int


@dataclass(frozen=True)
class FreshnessPolicy:
    timeframes: Dict[str, TimeframeFreshnessPolicy]

    def for_timeframe(self, timeframe: str) -> TimeframeFreshnessPolicy:
        if timeframe not in self.timeframes:
            raise KeyError(f"No freshness policy configured for timeframe={timeframe}")
        return self.timeframes[timeframe]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def timeframe_minutes(timeframe: str) -> int:
    if timeframe not in TIMEFRAME_MINUTES:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    return TIMEFRAME_MINUTES[timeframe]


def load_freshness_policy(path: str | Path) -> FreshnessPolicy:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    return freshness_policy_from_mapping(raw)


def freshness_policy_from_mapping(raw: Mapping) -> FreshnessPolicy:
    timeframes = {}
    for timeframe, config in (raw.get("timeframes") or {}).items():
        timeframes[timeframe] = TimeframeFreshnessPolicy(
            max_staleness_minutes=int(config["max_staleness_minutes"]),
            retention_candles=int(config.get("retention_candles", 200)),
        )

    if not timeframes:
        raise ValueError("Freshness policy must define at least one timeframe")

    return FreshnessPolicy(timeframes=timeframes)
