from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class PredictionRecord:
    id: str
    created_at: str
    symbol: str
    model_name: str
    model_hash: Optional[str]
    model_version: Optional[str]
    source: Optional[str]
    horizon_minutes: Optional[int]
    raw_prediction: Optional[float]
    volatility_ratio: Optional[float]
    volatility_change_pct: Optional[float]
    regime: Optional[str]
    actual_target: Optional[float] = None
    error: Optional[float] = None
    absolute_error: Optional[float] = None
    squared_error: Optional[float] = None
    label_available: int = 0
    request_id: Optional[str] = None
    latency_ms: Optional[float] = None
    input_snapshot_path: Optional[str] = None
