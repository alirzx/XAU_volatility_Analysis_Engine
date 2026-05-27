from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


NestedSequence = List[List[float]]


class Candle(BaseModel):
    timestamp: str
    open: float
    high: float
    low: float
    close: float
    volume: float


class ModelSummary(BaseModel):
    name: str
    model_type: str
    is_default: bool = False
    bundle_path: str
    metrics: Optional[Dict[str, Any]] = None


class ModelMetadataResponse(BaseModel):
    name: str
    model_type: str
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
    model_name: Optional[str] = Field(
        default=None,
        description="Model bundle name. Defaults to the configured best model.",
    )
    candles_5m: List[Candle]
    candles_15m: Optional[List[Candle]] = None
    candles_1h: Optional[List[Candle]] = None


class BatchPredictionRequest(BaseModel):
    model_name: Optional[str] = None
    samples: List[PredictionRequest]


class PredictionResponse(BaseModel):
    model_name: str
    model_type: str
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
