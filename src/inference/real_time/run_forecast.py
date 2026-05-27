from typing import Optional

import numpy as np

from src.inference.predict import ModelService
from src.utils.logger import get_logger


logger = get_logger()


class RollingForecaster:
    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.service = ModelService(model_name=model_name, device=device)

    def predict(
        self,
        x_5m: np.ndarray,
        x_15m: Optional[np.ndarray] = None,
        x_1h: Optional[np.ndarray] = None,
    ):
        response = self.service.predict(
            x_5m=x_5m,
            x_15m=x_15m,
            x_1h=x_1h,
        )

        logger.info(
            "Rolling forecast completed | "
            f"prediction={response['prediction']:.6f}"
        )

        return response
