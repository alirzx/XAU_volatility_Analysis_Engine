from pathlib import Path
from typing import Optional

import numpy as np

from src.api.config import settings
from src.api.services.model_loader import ForecastModelService


class ModelService(ForecastModelService):
    """Backward-compatible inference alias for the production model service."""


def load_model_service(
    model_name: Optional[str] = None,
    device: Optional[str] = None,
) -> ModelService:
    return ModelService(model_name or settings.default_model, device=device)


def predict_sequence(
    x_5m: np.ndarray,
    x_15m: Optional[np.ndarray] = None,
    x_1h: Optional[np.ndarray] = None,
    model_name: Optional[str] = None,
    device: Optional[str] = None,
):
    service = load_model_service(model_name=model_name, device=device)
    return service.predict(x_5m=x_5m, x_15m=x_15m, x_1h=x_1h)


def predict_sequence_index(
    index: int,
    model_name: Optional[str] = None,
    sequence_dir: str | Path = "data/sequences",
    device: Optional[str] = None,
):
    service = load_model_service(model_name=model_name, device=device)
    sequence_dir = Path(sequence_dir)

    x_5m = np.load(sequence_dir / "x_5m.npy", mmap_mode="r")[index]

    if service.model_type == "multi":
        x_15m = np.load(sequence_dir / "x_15m.npy", mmap_mode="r")[index]
        x_1h = np.load(sequence_dir / "x_1h.npy", mmap_mode="r")[index]
    else:
        x_15m = None
        x_1h = None

    timestamp = None
    timestamps_path = sequence_dir / "timestamps.npy"
    if timestamps_path.exists():
        timestamp = str(np.load(timestamps_path, mmap_mode="r")[index])

    return service.predict(
        x_5m=x_5m,
        x_15m=x_15m,
        x_1h=x_1h,
        timestamp=timestamp,
    )
