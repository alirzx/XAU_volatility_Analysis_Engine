from src.monitoring.drift import DriftMonitor
from src.monitoring.live_metrics import LiveMetricsService


def live_monitoring_report(limit: int = 500):
    return LiveMetricsService().live_summary(limit=limit)


def drift_report(limit: int = 500):
    return DriftMonitor().report(limit=limit)


def performance_report(limit: int = 500):
    return LiveMetricsService().performance(limit=limit)
