import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml

from src.models.deep_learning.tcn_model import TCNModel
from src.preprocessing.scaling import LeakageSafeScaler
from src.utils.logger import get_logger


logger = get_logger()


class ModelService:
    """
    Production inference contract for the best current model family: TCN.

    A valid bundle contains:
    - metadata.json
    - model.pt
    - model_config.yaml
    - scaler.joblib
    - feature_columns.json
    - target_spec.json
    """

    def __init__(
        self,
        bundle_dir: str | Path = "artifacts/model_bundles/tcn",
        device: Optional[str] = None,
    ):
        self.bundle_dir = Path(bundle_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.metadata = self._load_json("metadata.json")
        self.feature_columns = self._load_json("feature_columns.json")
        self.target_spec = self._load_json("target_spec.json")
        self.model_config = self._load_yaml("model_config.yaml")

        self.sequence_config = self.metadata.get("sequence_config", {})
        self.window = int(self.sequence_config.get("window_5m", 64))

        self.scaler = self._load_scaler()
        self.model = self._load_model()

        logger.info(
            "ModelService ready | "
            f"bundle={self.bundle_dir} | device={self.device} | "
            f"window={self.window} | features={len(self.feature_columns)}"
        )

    def _bundle_path(self, artifact_name: str) -> Path:
        path = self.bundle_dir / artifact_name

        if not path.exists():
            raise FileNotFoundError(f"Missing model bundle artifact: {path}")

        return path

    def _load_json(self, artifact_name: str) -> Any:
        path = self._bundle_path(artifact_name)

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        logger.info(f"Loaded inference artifact: {path}")
        return data

    def _load_yaml(self, artifact_name: str) -> Dict[str, Any]:
        path = self._bundle_path(artifact_name)

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        logger.info(f"Loaded inference config: {path}")
        return data

    def _load_scaler(self) -> LeakageSafeScaler:
        scaler_ref = self.metadata.get("scaler", "scaler.joblib")
        scaler_path = self._bundle_path(scaler_ref)
        scaler = LeakageSafeScaler.load(str(scaler_path))

        logger.info(f"Loaded inference scaler: {scaler_path}")
        return scaler

    def _build_model(self) -> TCNModel:
        model_cfg = self.model_config["model"]

        return TCNModel(
            input_dim=model_cfg["input_dim"],
            channels=model_cfg["channels"],
            kernel_size=model_cfg["kernel_size"],
            dropout=model_cfg["dropout"],
            output_dim=model_cfg.get("output_dim", 1),
        )

    def _load_model(self) -> TCNModel:
        checkpoint_ref = self.metadata.get("checkpoint", "model.pt")
        checkpoint_path = self._bundle_path(checkpoint_ref)

        model = self._build_model()

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
        )

        state_dict = (
            checkpoint["model_state_dict"]
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
            else checkpoint
        )

        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()

        logger.info(f"Loaded inference checkpoint: {checkpoint_path}")

        return model

    def validate_sequence(self, sequence: np.ndarray) -> np.ndarray:
        sequence = np.asarray(sequence, dtype=np.float32)

        if sequence.ndim != 2:
            raise ValueError(
                f"Expected sequence shape (window, features), got {sequence.shape}"
            )

        expected_shape = (self.window, len(self.feature_columns))

        if sequence.shape != expected_shape:
            raise ValueError(
                f"Sequence shape mismatch | expected={expected_shape} | "
                f"actual={sequence.shape}"
            )

        if not np.isfinite(sequence).all():
            raise ValueError("Sequence contains NaN or infinite values")

        return sequence

    @torch.no_grad()
    def predict_from_sequence(self, sequence: np.ndarray) -> Dict[str, Any]:
        sequence = self.validate_sequence(sequence)

        scaled = self.scaler.transform(sequence).astype(np.float32)

        tensor = (
            torch.as_tensor(scaled, dtype=torch.float32)
            .unsqueeze(0)
            .to(self.device)
        )

        prediction = self.model(tensor).detach().cpu().numpy().reshape(-1)[0]

        response = {
            "model_name": self.metadata.get("model_name", "tcn"),
            "prediction": float(prediction),
            "target": self.target_spec,
            "input_shape": list(sequence.shape),
            "volatility_regime": (
                "expansion" if prediction > 0 else "contraction"
            ),
        }

        logger.info(
            "Inference completed | "
            f"prediction={response['prediction']:.6f} | "
            f"regime={response['volatility_regime']}"
        )

        return response


def load_model_service(
    bundle_dir: str | Path = "artifacts/model_bundles/tcn",
    device: Optional[str] = None,
) -> ModelService:
    return ModelService(bundle_dir=bundle_dir, device=device)


def predict_sequence(
    sequence: np.ndarray,
    bundle_dir: str | Path = "artifacts/model_bundles/tcn",
    device: Optional[str] = None,
) -> Dict[str, Any]:
    service = load_model_service(bundle_dir=bundle_dir, device=device)
    return service.predict_from_sequence(sequence)
