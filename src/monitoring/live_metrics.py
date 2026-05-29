from math import sqrt
from statistics import mean, median
from typing import Any, Dict, List

from src.storage.prediction_repository import PredictionRepository, get_prediction_repository


class LiveMetricsService:
    def __init__(self, repository: PredictionRepository | None = None):
        self.repository = repository or get_prediction_repository()

    def live_summary(self, limit: int = 500) -> Dict[str, Any]:
        records = self.repository.recent(limit=limit)
        values = [r.raw_prediction for r in records if r.raw_prediction is not None]
        pct = [r.volatility_change_pct for r in records if r.volatility_change_pct is not None]
        expansions = [r for r in records if r.regime == "expansion"]
        contractions = [r for r in records if r.regime == "contraction"]
        return {
            "count": len(records),
            "label_status": self.repository.label_status(),
            "prediction": _distribution(values),
            "volatility_change_pct": _distribution(pct),
            "regime_frequency": {
                "expansion": len(expansions) / len(records) if records else 0.0,
                "contraction": len(contractions) / len(records) if records else 0.0,
                "neutral": (
                    len([r for r in records if r.regime == "neutral"]) / len(records)
                    if records
                    else 0.0
                ),
            },
            "recent": [record.__dict__ for record in records[:50]],
        }

    def performance(self, limit: int = 500) -> Dict[str, Any]:
        records = self.repository.recent(limit=limit, labeled_only=True)
        errors = [r.error for r in records if r.error is not None]
        abs_errors = [abs(e) for e in errors]
        sq_errors = [e * e for e in errors]
        raw = [r.raw_prediction for r in records if r.raw_prediction is not None]
        actual = [r.actual_target for r in records if r.actual_target is not None]

        return {
            "count": len(records),
            "mae": mean(abs_errors) if abs_errors else None,
            "rmse": sqrt(mean(sq_errors)) if sq_errors else None,
            "bias": mean(errors) if errors else None,
            "direction_accuracy": _direction_accuracy(raw, actual),
            "recent_labeled": [record.__dict__ for record in records[:50]],
        }


def _distribution(values: List[float]) -> Dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "median": None,
            "min": None,
            "max": None,
        }
    avg = mean(values)
    variance = mean([(v - avg) ** 2 for v in values])
    return {
        "count": len(values),
        "mean": avg,
        "std": sqrt(variance),
        "median": median(values),
        "min": min(values),
        "max": max(values),
    }


def _direction_accuracy(predictions: List[float], actuals: List[float]):
    if not predictions or len(predictions) != len(actuals):
        return None
    matches = [
        (pred >= 0 and actual >= 0) or (pred < 0 and actual < 0)
        for pred, actual in zip(predictions, actuals)
    ]
    return sum(matches) / len(matches) if matches else None
