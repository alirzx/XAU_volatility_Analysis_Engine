from pathlib import Path
from typing import Optional

import numpy as np

from src.inference.predict import ModelService
from src.utils.logger import get_logger


logger = get_logger()


class RollingForecaster:
    def __init__(
        self,
        bundle_dir: str | Path = "artifacts/model_bundles/tcn",
        device: Optional[str] = None,
    ):
        self.service = ModelService(bundle_dir=bundle_dir, device=device)

    def predict(self, sequence: np.ndarray):
        response = self.service.predict_from_sequence(sequence)

        logger.info(
            "Rolling forecast completed | "
            f"prediction={response['prediction']:.6f}"
        )

        return response
