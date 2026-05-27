import numpy as np
from fastapi import APIRouter, HTTPException

from src.api.config import settings
from src.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    PredictionRequest,
    PredictionResponse,
    SequenceIndexPredictionRequest,
)
from src.api.services.model_loader import get_model_service
from src.evaluation.target_transforms import transform_log_relative_value


router = APIRouter(prefix="/predict", tags=["predictions"])


@router.post("", response_model=PredictionResponse)
def predict(payload: PredictionRequest):
    try:
        service = get_model_service(payload.model_name)
        return service.predict(
            x_5m=payload.x_5m,
            x_15m=payload.x_15m,
            x_1h=payload.x_1h,
            timestamp=payload.timestamp,
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/batch", response_model=BatchPredictionResponse)
def predict_batch(payload: BatchPredictionRequest):
    try:
        service = get_model_service(payload.model_name)
        predictions = [
            service.predict(
                x_5m=sample.x_5m,
                x_15m=sample.x_15m,
                x_1h=sample.x_1h,
                timestamp=sample.timestamp,
            )
            for sample in payload.samples
        ]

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

        response = service.predict(
            x_5m=x_5m,
            x_15m=x_15m,
            x_1h=x_1h,
            timestamp=timestamp,
        )
        actual_target = float(y[payload.index])
        response["actual_target"] = actual_target
        response["actual_target_transformed"] = transform_log_relative_value(
            actual_target
        )
        response["sequence_index"] = payload.index
        return response

    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
