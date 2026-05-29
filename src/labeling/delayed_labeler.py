from typing import Any, Dict, Optional

from src.labeling.target_rebuilder import (
    label_windows,
    rebuild_log_relative_volatility_target,
)
from src.market_data.provider_factory import build_market_data_provider
from src.storage.prediction_repository import PredictionRepository, get_prediction_repository


class DelayedLabeler:
    def __init__(
        self,
        repository: Optional[PredictionRepository] = None,
        provider_name: Optional[str] = None,
    ):
        self.repository = repository or get_prediction_repository()
        self.provider_name = provider_name

    def run(self, limit: int = 100) -> Dict[str, Any]:
        due = self.repository.unlabeled_due(limit=limit)
        labeled = 0
        errors = []

        for record in due:
            try:
                actual = self._label_record(record)
                self.repository.update_label(record.id, actual)
                labeled += 1
            except Exception as exc:
                errors.append(
                    {
                        "prediction_id": record.id,
                        "symbol": record.symbol,
                        "created_at": record.created_at,
                        "error": str(exc),
                    }
                )

        return {
            "status": "completed",
            "due": len(due),
            "labeled": labeled,
            "errors": errors,
        }

    def _label_record(self, record) -> float:
        horizon = int(record.horizon_minutes or 240)
        windows = label_windows(record.created_at, horizon)
        provider = build_market_data_provider(record.source or self.provider_name)

        baseline = provider.fetch_candles_between(
            symbol=record.symbol,
            timeframe="5m",
            start=windows["baseline_start"],
            end=windows["baseline_end"],
        )
        future = provider.fetch_candles_between(
            symbol=record.symbol,
            timeframe="5m",
            start=windows["future_start"],
            end=windows["future_end"],
        )
        return rebuild_log_relative_volatility_target(
            prediction_time=record.created_at,
            baseline_candles=baseline,
            future_candles=future,
        )
