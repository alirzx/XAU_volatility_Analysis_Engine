from collections import defaultdict, deque
from threading import Lock
from typing import Any, Dict


class LatencyMonitor:
    def __init__(self, max_samples_per_route: int = 1000):
        self.max_samples_per_route = max_samples_per_route
        self._samples = defaultdict(lambda: deque(maxlen=max_samples_per_route))
        self._lock = Lock()

    def record(self, path: str, method: str, latency_ms: float) -> None:
        key = f"{method.upper()} {path}"
        with self._lock:
            self._samples[key].append(float(latency_ms))

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            routes = {}
            for key, values in self._samples.items():
                arr = sorted(values)
                if not arr:
                    continue
                routes[key] = {
                    "count": len(arr),
                    "mean_ms": sum(arr) / len(arr),
                    "p50_ms": self._percentile(arr, 0.50),
                    "p95_ms": self._percentile(arr, 0.95),
                    "max_ms": max(arr),
                }

        return {"routes": routes}

    @staticmethod
    def _percentile(values, q: float) -> float:
        if not values:
            return 0.0
        idx = min(len(values) - 1, max(0, int(round((len(values) - 1) * q))))
        return values[idx]


latency_monitor = LatencyMonitor()
