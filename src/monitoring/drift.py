from typing import Any, Dict

from src.monitoring.live_metrics import LiveMetricsService
from src.monitoring.reference_stats import load_reference_stats


class DriftMonitor:
    def __init__(self, metrics: LiveMetricsService | None = None):
        self.metrics = metrics or LiveMetricsService()

    def report(self, limit: int = 500) -> Dict[str, Any]:
        live = self.metrics.live_summary(limit=limit)
        performance = self.metrics.performance(limit=limit)
        prediction = live["prediction"]
        pct = live["volatility_change_pct"]
        expansion_frequency = live["regime_frequency"]["expansion"]

        warnings = []
        if prediction["count"] == 0:
            warnings.append("no_live_predictions")
        if pct["std"] is not None and pct["std"] > 200:
            warnings.append("high_prediction_volatility")
        if expansion_frequency > 0.95:
            warnings.append("regime_distribution_mostly_expansion")
        if performance["bias"] is not None and abs(performance["bias"]) > 0.25:
            warnings.append("high_labeled_bias")

        return {
            "status": "warning" if warnings else "ok",
            "warnings": warnings,
            "feature_drift": load_reference_stats(),
            "prediction_drift": {
                "raw_prediction": prediction,
                "volatility_change_pct": pct,
                "regime_frequency": live["regime_frequency"],
            },
            "residual_drift": performance,
        }
