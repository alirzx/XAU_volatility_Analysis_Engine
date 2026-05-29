import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml

from src.api.config import settings
from src.api.services.model_registry import get_registry
from src.model_registry.registry import get_production_registry
from src.data.scalers.rubost_scaler_pipeline import MultiTimeframeScalerPipeline
from src.evaluation.target_transforms import transform_log_relative_value
from src.models.deep_learning.bidirectional_multibranch_lstm import (
    BidirectionalMultiBranchLSTM,
)
from src.models.deep_learning.gru_model import GRUModel
from src.models.deep_learning.lstm_model import LSTMModel
from src.models.deep_learning.multibranch_lstm import MultiBranchLSTM
from src.models.deep_learning.tcn_model import TCNModel
from src.models.transformers.transformer_model import TransformerModel
from src.preprocessing.scaling import LeakageSafeScaler
from src.utils.logger import get_logger


logger = get_logger()


class ForecastModelService:
    def __init__(self, model_name: str, device: Optional[str] = None):
        self.model_name = model_name or get_production_registry().champion_name()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.registry = get_registry()
        self.bundle_dir = self.registry.bundle_dir(self.model_name)

        self.metadata = self._load_json("metadata.json")
        self.model_type = self.metadata["model_type"]
        self.model_version = (
            self.metadata.get("model_version")
            or self.metadata.get("created_at")
            or self.metadata.get("training_completed_at")
        )
        self.model_hash = self.registry.model_hash(self.model_name)
        self.feature_columns = self._load_json("feature_columns.json")
        self.target_spec = self._load_json("target_spec.json")
        self.model_config = self._load_yaml("model_config.yaml")
        self.metrics = self.registry.load_metrics(self.model_name)

        self.sequence_config = self.metadata.get("sequence_config", {})
        self.scaler = self._load_scaler()
        self.model = self._load_model()

        logger.info(
            "ForecastModelService ready | "
            f"model={self.model_name} | type={self.model_type} | "
            f"device={self.device}"
        )

    def _path(self, artifact_name: str) -> Path:
        path = self.bundle_dir / artifact_name

        if not path.exists():
            raise FileNotFoundError(f"Missing artifact: {path}")

        return path

    def _load_json(self, artifact_name: str) -> Any:
        with open(self._path(artifact_name), "r", encoding="utf-8") as f:
            return json.load(f)

    def _load_yaml(self, artifact_name: str) -> Dict[str, Any]:
        with open(self._path(artifact_name), "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def _load_scaler(self):
        scaler_ref = self.metadata.get("scaler")

        if not scaler_ref:
            return None

        scaler_path = self._path(scaler_ref)

        if self.model_type == "multi":
            scaler = MultiTimeframeScalerPipeline()
            scaler.load(str(scaler_path))
            return scaler

        return LeakageSafeScaler.load(str(scaler_path))

    def _build_model(self):
        cfg = self.model_config["model"]

        if self.model_name == "tcn":
            return TCNModel(
                input_dim=cfg["input_dim"],
                channels=cfg["channels"],
                kernel_size=cfg["kernel_size"],
                dropout=cfg["dropout"],
                output_dim=cfg.get("output_dim", 1),
            )

        if self.model_name == "lstm":
            return LSTMModel(
                input_dim=cfg["input_dim"],
                hidden_dim=cfg["hidden_dim"],
                num_layers=cfg["num_layers"],
                dropout=cfg["dropout"],
                output_dim=cfg.get("output_dim", 1),
            )

        if self.model_name == "gru":
            return GRUModel(
                input_dim=cfg["input_dim"],
                hidden_dim=cfg["hidden_dim"],
                num_layers=cfg["num_layers"],
                dropout=cfg["dropout"],
                output_dim=cfg.get("output_dim", 1),
            )

        if self.model_name == "transformer":
            return TransformerModel(
                input_dim=cfg["input_dim"],
                d_model=cfg["d_model"],
                nhead=cfg["nhead"],
                num_layers=cfg["num_layers"],
                dropout=cfg["dropout"],
                output_dim=cfg.get("output_dim", 1),
            )

        if self.model_name == "multibranch_lstm":
            return MultiBranchLSTM(
                input_dim=cfg["input_dim"],
                hidden_dim=cfg["hidden_dim"],
                fusion_dim=cfg["fusion_dim"],
                dropout=cfg["dropout"],
            )

        if self.model_name == "bidirectional_multibranch_lstm":
            return BidirectionalMultiBranchLSTM(
                input_dim=cfg["input_dim"],
                hidden_dim=cfg["hidden_dim"],
                fusion_dim=cfg["fusion_dim"],
                dropout=cfg["dropout"],
            )

        raise ValueError(f"Unsupported model bundle: {self.model_name}")

    def _load_model(self):
        checkpoint_ref = self.metadata.get("checkpoint", "model.pt")
        checkpoint_path = self._path(checkpoint_ref)
        model = self._build_model()
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        state_dict = (
            checkpoint["model_state_dict"]
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
            else checkpoint
        )
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        return model

    def _expected_single_shape(self):
        return (
            int(self.sequence_config.get("window_5m", 64)),
            len(self.feature_columns),
        )

    def _expected_multi_shapes(self):
        n_features = len(self.feature_columns)
        return {
            "x_5m": (int(self.sequence_config.get("window_5m", 64)), n_features),
            "x_15m": (int(self.sequence_config.get("window_15m", 32)), n_features),
            "x_1h": (int(self.sequence_config.get("window_1h", 16)), n_features),
        }

    @staticmethod
    def _as_float_array(value, name: str) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float32)

        if arr.ndim != 2:
            raise ValueError(f"{name} must be 2D, got shape={arr.shape}")

        if not np.isfinite(arr).all():
            raise ValueError(f"{name} contains NaN or infinite values")

        return arr

    @staticmethod
    def _check_shape(arr: np.ndarray, expected, name: str):
        if arr.shape != expected:
            raise ValueError(
                f"{name} shape mismatch | expected={expected} | actual={arr.shape}"
            )

    def predict(self, x_5m, x_15m=None, x_1h=None, timestamp: Optional[str] = None):
        if self.model_type == "multi":
            return self._predict_multi(x_5m, x_15m, x_1h, timestamp)

        return self._predict_single(x_5m, timestamp)

    def _predict_single(self, x_5m, timestamp: Optional[str]):
        x = self._as_float_array(x_5m, "x_5m")
        self._check_shape(x, self._expected_single_shape(), "x_5m")

        if self.scaler is not None:
            x = self.scaler.transform(x).astype(np.float32)

        tensor = torch.as_tensor(x, dtype=torch.float32).unsqueeze(0).to(self.device)

        with torch.no_grad():
            prediction = self.model(tensor).detach().cpu().numpy().reshape(-1)[0]

        return self._response(float(prediction), timestamp, {"x_5m": list(x.shape)})

    def _predict_multi(self, x_5m, x_15m, x_1h, timestamp: Optional[str]):
        if x_15m is None or x_1h is None:
            raise ValueError("Multi-input model requires x_5m, x_15m, and x_1h")

        arrays = {
            "x_5m": self._as_float_array(x_5m, "x_5m"),
            "x_15m": self._as_float_array(x_15m, "x_15m"),
            "x_1h": self._as_float_array(x_1h, "x_1h"),
        }

        expected = self._expected_multi_shapes()
        for name, arr in arrays.items():
            self._check_shape(arr, expected[name], name)

        if self.scaler is not None:
            arrays = {
                name: self.scaler.transform(arr).astype(np.float32)
                for name, arr in arrays.items()
            }

        tensors = {
            name: torch.as_tensor(arr, dtype=torch.float32).unsqueeze(0).to(self.device)
            for name, arr in arrays.items()
        }

        with torch.no_grad():
            prediction = (
                self.model(tensors["x_5m"], tensors["x_15m"], tensors["x_1h"])
                .detach()
                .cpu()
                .numpy()
                .reshape(-1)[0]
            )

        return self._response(
            float(prediction),
            timestamp,
            {name: list(arr.shape) for name, arr in arrays.items()},
        )

    def _response(self, prediction: float, timestamp, input_shapes):
        prediction_transformed = transform_log_relative_value(
            prediction,
            neutral_threshold_pct=settings.volatility_regime_neutral_pct,
        )

        return {
            "model_name": self.model_name,
            "model_type": self.model_type,
            "model_version": self.model_version,
            "model_hash": self.model_hash,
            "prediction": prediction,
            "prediction_transformed": prediction_transformed,
            "volatility_regime": prediction_transformed["volatility_regime"],
            "timestamp": timestamp,
            "target": self.target_spec,
            "input_shapes": input_shapes,
            "metrics": self.metrics,
        }


@lru_cache(maxsize=8)
def get_model_service(model_name: Optional[str] = None) -> ForecastModelService:
    if model_name in (None, "", "champion"):
        model_name = get_production_registry().champion_name()
    return ForecastModelService(model_name)
