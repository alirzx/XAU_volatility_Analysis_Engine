from pathlib import Path

import joblib
import numpy as np
from sklearn.preprocessing import RobustScaler


class LeakageSafeScaler:
    """
    Fits only on training data.
    Applies same scaler to validation/test.
    """

    def __init__(self):
        self.scaler = RobustScaler()

    def fit(self, x_train: np.ndarray):
        self.scaler.fit(x_train)

    def transform(self, x: np.ndarray):
        return self.scaler.transform(x)

    def fit_transform(self, x_train: np.ndarray):
        return self.scaler.fit_transform(x_train)

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.scaler, path)

    @classmethod
    def load(cls, path: str):
        instance = cls()
        instance.scaler = joblib.load(path)
        return instance