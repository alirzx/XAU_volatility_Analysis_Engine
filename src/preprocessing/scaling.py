from pathlib import Path
import joblib
import numpy as np
from sklearn.preprocessing import RobustScaler

from src.utils.logger import get_logger

logger = get_logger()


class LeakageSafeScaler:

    def __init__(self):
        self.scaler = RobustScaler()
        self._is_fitted = False

    def fit(self, x_train: np.ndarray):

        if self._is_fitted:
            logger.warning("Scaler already fitted - skipping refit")
            return

        x_train = self._flatten(x_train)

        logger.info(f"[SCALER] Fit shape: {x_train.shape}")

        self.scaler.fit(x_train)
        self._is_fitted = True

    def transform(self, x: np.ndarray):

        if not self._is_fitted:
            raise RuntimeError("Scaler not fitted")

        original_shape = x.shape
        x = self._flatten(x)
        transformed = self.scaler.transform(x)
        return transformed.reshape(original_shape)

    def fit_transform(self, x: np.ndarray):
        original_shape = x.shape
        x = self._flatten(x)
        self._is_fitted = True
        transformed = self.scaler.fit_transform(x)
        return transformed.reshape(original_shape)

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str):
        return joblib.load(path)

    @staticmethod
    def _flatten(x):
        if x.ndim == 3:
            b, t, f = x.shape
            return x.reshape(b * t, f)
        return x
