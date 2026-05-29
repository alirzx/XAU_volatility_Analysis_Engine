from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

from src.api.config import settings
from src.api.services.live_features import minimum_raw_candles
from src.api.services.model_loader import get_model_service
from src.market_data.provider_factory import build_market_data_provider
from src.streaming.candle_buffer import CandleBuffer
from src.streaming.freshness import load_freshness_policy


class LiveStreamState:
    def __init__(self):
        self.policy = load_freshness_policy(settings.freshness_config_path)
        self.buffer = CandleBuffer(self.policy)

    def required_raw_candles(self, model_name: Optional[str]) -> Dict[str, int]:
        service = get_model_service(self._normalize_model_name(model_name))
        cfg = service.sequence_config
        required = {"5m": minimum_raw_candles(int(cfg.get("window_5m", 64)))}

        if service.model_type == "multi":
            required["15m"] = minimum_raw_candles(int(cfg.get("window_15m", 32)))
            required["1h"] = minimum_raw_candles(int(cfg.get("window_1h", 16)))

        return required

    def refresh(
        self,
        symbol: str,
        model_name: Optional[str] = None,
        source: Optional[str] = None,
    ) -> Dict:
        required = self.required_raw_candles(model_name)
        provider = build_market_data_provider(source)

        for timeframe, minimum in required.items():
            retention = self.policy.for_timeframe(timeframe).retention_candles
            limit = max(retention, minimum)
            candles = provider.fetch_historical_candles(symbol, timeframe, limit=limit)
            self.buffer.update(symbol, timeframe, candles)

        validations = self.buffer.validate_required(symbol, required)
        return {
            "symbol": symbol,
            "source": source,
            "required_raw_candles": required,
            "timeframes": {
                timeframe: validation.__dict__
                for timeframe, validation in validations.items()
            },
        }

    def status(self, symbol: Optional[str] = None, model_name: Optional[str] = None) -> Dict:
        required = self.required_raw_candles(model_name) if model_name else None
        return self.buffer.status(symbol=symbol, required=required)

    def latest_windows(self, symbol: str, model_name: Optional[str] = None):
        required = self.required_raw_candles(model_name)
        validations = self.buffer.validate_required(symbol, required)
        failures = [v for v in validations.values() if v.status != "ready"]
        if failures:
            failure = failures[0]
            raise ValueError(
                {
                    "status": "rejected",
                    "reason": failure.reason,
                    "details": failure.__dict__,
                }
            )
        return self.buffer.get_windows(symbol, required), validations

    @staticmethod
    def _normalize_model_name(model_name: Optional[str]) -> Optional[str]:
        if model_name in (None, "", "champion"):
            return None
        return model_name


@lru_cache(maxsize=1)
def get_live_stream_state() -> LiveStreamState:
    return LiveStreamState()
