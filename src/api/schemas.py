from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


NestedSequence = List[List[float]]


class Candle(BaseModel):
    timestamp: datetime = Field(
        description="Timezone-aware candle timestamp, for example 2026-01-01T00:00:00Z.",
        examples=["2026-01-01T00:00:00Z"],
    )
    open: float = Field(gt=0, examples=[2000.0])
    high: float = Field(gt=0, examples=[2001.0])
    low: float = Field(gt=0, examples=[1999.0])
    close: float = Field(gt=0, examples=[2000.5])
    volume: float = Field(ge=0, examples=[100.0])


class ModelSummary(BaseModel):
    name: str
    model_type: str
    status: Optional[str] = None
    is_default: bool = False
    bundle_path: str
    model_version: Optional[str] = None
    model_hash: Optional[str] = None
    metrics: Optional[Dict[str, Any]] = None


class ModelMetadataResponse(BaseModel):
    name: str
    model_type: str
    model_version: Optional[str] = None
    model_hash: Optional[str] = None
    metadata: Dict[str, Any]
    target_spec: Dict[str, Any]
    feature_columns: List[str]
    metrics: Optional[Dict[str, Any]] = None


class PredictionRequest(BaseModel):
    model_name: Optional[str] = Field(
        default=None,
        description="Model bundle name. Defaults to the configured best model.",
    )
    x_5m: NestedSequence
    x_15m: Optional[NestedSequence] = None
    x_1h: Optional[NestedSequence] = None
    timestamp: Optional[str] = None


class CandlePredictionRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "model_name": "transformer",
                "candles_5m": [
                    {
                        "timestamp": "2026-01-01T00:00:00Z",
                        "open": 2000.0,
                        "high": 2001.0,
                        "low": 1999.0,
                        "close": 2000.5,
                        "volume": 100.0,
                    }
                ],
                "candles_15m": None,
                "candles_1h": None,
            }
        }
    )

    model_name: Optional[str] = Field(
        default=None,
        description="Model bundle name. Defaults to the configured best model.",
    )
    candles_5m: List[Candle] = Field(
        min_length=1,
        description=(
            "Raw 5m OHLCV candles. In practice, send at least rolling warmup "
            "+ model window candles; for transformer this is about 112 candles."
        ),
    )
    candles_15m: Optional[List[Candle]] = None
    candles_1h: Optional[List[Candle]] = None


class BatchPredictionRequest(BaseModel):
    model_name: Optional[str] = None
    samples: List[PredictionRequest]


class PredictionResponse(BaseModel):
    request_id: Optional[str] = None
    model_name: str
    model_type: str
    model_version: Optional[str] = None
    model_hash: Optional[str] = None
    prediction: float
    prediction_transformed: Dict[str, Any]
    volatility_regime: str
    timestamp: Optional[str] = None
    target: Dict[str, Any]
    input_shapes: Dict[str, List[int]]
    metrics: Optional[Dict[str, Any]] = None
    actual_target: Optional[float] = None
    actual_target_transformed: Optional[Dict[str, Any]] = None
    sequence_index: Optional[int] = None


class BatchPredictionResponse(BaseModel):
    model_name: str
    predictions: List[PredictionResponse]


class SequenceIndexPredictionRequest(BaseModel):
    model_name: Optional[str] = None
    index: int = Field(ge=0)


class BufferRefreshRequest(BaseModel):
    symbol: str = Field(default="XAUUSD")
    model_name: Optional[str] = Field(
        default="champion",
        description="Model bundle name or champion for the registry champion.",
    )
    source: Optional[str] = Field(
        default=None,
        description="Market-data provider name. Defaults to XAU_MARKET_DATA_PROVIDER.",
    )


class LiveForecastRequest(BufferRefreshRequest):
    refresh_buffer: bool = Field(
        default=True,
        description="Fetch latest provider candles before forecasting.",
    )


class ForecastStreamRequest(BufferRefreshRequest):
    refresh_buffer: bool = True
    interval_seconds: float = Field(default=60.0, ge=1.0, le=3600.0)
    iterations: int = Field(
        default=1,
        ge=0,
        le=10000,
        description="Number of events to emit. Use 0 for an open-ended stream.",
    )


class LabelRunRequest(BaseModel):
    limit: int = Field(default=100, ge=1, le=5000)
    source: Optional[str] = Field(
        default=None,
        description="Optional provider override for delayed label rebuilding.",
    )


class WarmupResponse(BaseModel):
    model_name: str
    status: str
    model_version: Optional[str] = None
    model_hash: Optional[str] = None


class ReloadResponse(BaseModel):
    model_name: str
    status: str
    model_version: Optional[str] = None
    model_hash: Optional[str] = None
