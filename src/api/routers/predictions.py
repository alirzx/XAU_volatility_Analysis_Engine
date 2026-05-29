import numpy as np
from datetime import datetime, timedelta, timezone
from fastapi import APIRouter, HTTPException

from src.api.config import settings
from src.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CandlePredictionRequest,
    PredictionRequest,
    PredictionResponse,
    SequenceIndexPredictionRequest,
)
from src.api.services.model_loader import get_model_service
from src.api.services.live_features import latest_feature_window, minimum_raw_candles
from src.api.services.audit_logger import prediction_audit_logger
from src.api.middleware.request_id import get_request_id
from src.evaluation.target_transforms import transform_log_relative_value


router = APIRouter(prefix="/predict", tags=["predictions"])


def _attach_request_id(response: dict):
    response["request_id"] = get_request_id()
    return response


def _synthetic_candles(count: int, step_minutes: int):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    candles = []

    for i in range(count):
        close = 2000.0 + np.sin(i / 7.0) * 3.0 + i * 0.03
        open_ = close - 0.2
        high = max(open_, close) + 0.8
        low = min(open_, close) - 0.8
        candles.append(
            {
                "timestamp": (start + timedelta(minutes=step_minutes * i)).isoformat(),
                "open": round(open_, 5),
                "high": round(high, 5),
                "low": round(low, 5),
                "close": round(close, 5),
                "volume": float(1000 + i),
            }
        )

    return candles


@router.get("/from-candles/example")
def candle_prediction_example(model_name: str | None = None):
    service = get_model_service(model_name)
    cfg = service.sequence_config

    payload = {
        "model_name": service.model_name,
        "candles_5m": _synthetic_candles(
            minimum_raw_candles(int(cfg.get("window_5m", 64))),
            5,
        ),
        "candles_15m": None,
        "candles_1h": None,
    }

    if service.model_type == "multi":
        payload["candles_15m"] = _synthetic_candles(
            minimum_raw_candles(int(cfg.get("window_15m", 32))),
            15,
        )
        payload["candles_1h"] = _synthetic_candles(
            minimum_raw_candles(int(cfg.get("window_1h", 16))),
            60,
        )

    return {
        "description": (
            "Use this payload as a Swagger/curl smoke-test example. The endpoint "
            "requires real ISO timestamps and enough candle history to compute "
            "rolling features before constructing the model window."
        ),
        "minimum_raw_candles": {
            "x_5m": minimum_raw_candles(int(cfg.get("window_5m", 64))),
            "x_15m": (
                minimum_raw_candles(int(cfg.get("window_15m", 32)))
                if service.model_type == "multi"
                else None
            ),
            "x_1h": (
                minimum_raw_candles(int(cfg.get("window_1h", 16)))
                if service.model_type == "multi"
                else None
            ),
        },
        "payload": payload,
    }


@router.post("", response_model=PredictionResponse)
def predict(payload: PredictionRequest):
    try:
        service = get_model_service(payload.model_name)
        response = _attach_request_id(service.predict(
            x_5m=payload.x_5m,
            x_15m=payload.x_15m,
            x_1h=payload.x_1h,
            timestamp=payload.timestamp,
        ))
        prediction_audit_logger.log_prediction(response, source="feature_window")
        return response
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/from-candles", response_model=PredictionResponse)
def predict_from_candles(payload: CandlePredictionRequest):
    try:
        service = get_model_service(payload.model_name)
        cfg = service.sequence_config
        feature_columns = service.feature_columns

        x_5m, timestamp = latest_feature_window(
            candles=payload.candles_5m,
            feature_columns=feature_columns,
            window=int(cfg.get("window_5m", 64)),
            name="candles_5m",
        )

        if service.model_type == "multi":
            if payload.candles_15m is None or payload.candles_1h is None:
                raise ValueError(
                    "Multi-input model requires candles_5m, candles_15m, and "
                    "candles_1h"
                )

            x_15m, _ = latest_feature_window(
                candles=payload.candles_15m,
                feature_columns=feature_columns,
                window=int(cfg.get("window_15m", 32)),
                name="candles_15m",
            )
            x_1h, _ = latest_feature_window(
                candles=payload.candles_1h,
                feature_columns=feature_columns,
                window=int(cfg.get("window_1h", 16)),
                name="candles_1h",
            )
        else:
            x_15m = None
            x_1h = None

        response = _attach_request_id(service.predict(
            x_5m=x_5m,
            x_15m=x_15m,
            x_1h=x_1h,
            timestamp=timestamp,
        ))
        prediction_audit_logger.log_prediction(response, source="candles")
        return response

    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/batch", response_model=BatchPredictionResponse)
def predict_batch(payload: BatchPredictionRequest):
    try:
        service = get_model_service(payload.model_name)
        predictions = [
            _attach_request_id(service.predict(
                x_5m=sample.x_5m,
                x_15m=sample.x_15m,
                x_1h=sample.x_1h,
                timestamp=sample.timestamp,
            ))
            for sample in payload.samples
        ]

        for i, response in enumerate(predictions):
            prediction_audit_logger.log_prediction(
                response,
                source="feature_window_batch",
                extra={"batch_position": i},
            )

        return BatchPredictionResponse(
            model_name=service.model_name,
            predictions=predictions,
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/sequence-index", response_model=PredictionResponse)
def predict_from_sequence_index(payload: SequenceIndexPredictionRequest):
    try:
        service = get_model_service(payload.model_name)
        sequence_root = settings.sequence_root

        y = np.load(sequence_root / "y.npy", mmap_mode="r")

        if payload.index >= len(y):
            raise ValueError(f"index out of range: {payload.index} >= {len(y)}")

        x_5m = np.load(sequence_root / "x_5m.npy", mmap_mode="r")[payload.index]
        timestamp = None

        timestamps_path = sequence_root / "timestamps.npy"
        if timestamps_path.exists():
            timestamp = str(np.load(timestamps_path, mmap_mode="r")[payload.index])

        if service.model_type == "multi":
            x_15m = np.load(sequence_root / "x_15m.npy", mmap_mode="r")[
                payload.index
            ]
            x_1h = np.load(sequence_root / "x_1h.npy", mmap_mode="r")[payload.index]
        else:
            x_15m = None
            x_1h = None

        response = _attach_request_id(service.predict(
            x_5m=x_5m,
            x_15m=x_15m,
            x_1h=x_1h,
            timestamp=timestamp,
        ))
        actual_target = float(y[payload.index])
        response["actual_target"] = actual_target
        response["actual_target_transformed"] = transform_log_relative_value(
            actual_target,
            neutral_threshold_pct=settings.volatility_regime_neutral_pct,
        )
        response["sequence_index"] = payload.index
        prediction_audit_logger.log_prediction(
            response,
            source="sequence_index",
            extra={"actual_target": actual_target},
        )
        return response

    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
