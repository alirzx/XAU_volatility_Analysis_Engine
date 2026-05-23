from pathlib import Path
import joblib
import numpy as np
from sklearn.preprocessing import RobustScaler

from src.utils.logger import get_logger

logger = get_logger()


class LeakageSafeScaler:
    """
    Strict leakage-safe scaler:
    - Fit ONLY on training data
    - Transform shared across all splits
    - Prevent accidental refitting
    """

    def __init__(self):
        self.scaler = RobustScaler()
        self._is_fitted = False

    def fit(self, x_train: np.ndarray):

        if self._is_fitted:
            raise RuntimeError("Scaler already fitted. Preventing leakage.")

        x_train = self._ensure_2d(x_train)

        logger.info(
            f"[SCALER] Fitting on shape={x_train.shape}"
        )

        self.scaler.fit(x_train)
        self._is_fitted = True

    def transform(self, x: np.ndarray):

        if not self._is_fitted:
            raise RuntimeError("Scaler must be fitted before transform.")

        x = self._ensure_2d(x)
        return self.scaler.transform(x)

    def fit_transform(self, x_train: np.ndarray):

        x_train = self._ensure_2d(x_train)

        logger.info(
            f"[SCALER] Fit-Transform on shape={x_train.shape}"
        )

        self._is_fitted = True
        return self.scaler.fit_transform(x_train)

    def save(self, path: str):

        Path(path).parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"[SCALER] Saving to {path}")

        joblib.dump(
            {
                "scaler": self.scaler,
                "is_fitted": self._is_fitted,
            },
            path,
        )

    @classmethod
    def load(cls, path: str):

        instance = cls()
        payload = joblib.load(path)

        instance.scaler = payload["scaler"]
        instance._is_fitted = payload.get("is_fitted", True)

        return instance

    @staticmethod
    def _ensure_2d(x: np.ndarray):

        if x.ndim == 3:
            # (batch, seq, features) -> flatten time dimension
            b, t, f = x.shape
            return x.reshape(b * t, f)

        if x.ndim == 2:
            return x

        raise ValueError(f"Unsupported shape: {x.shape}")