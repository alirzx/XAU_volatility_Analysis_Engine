import numpy as np
from src.preprocessing.scaling import LeakageSafeScaler
from src.utils.logger import get_logger

logger = get_logger()


class MultiTimeframeScalerPipeline:

    def __init__(self):
        self.scaler = LeakageSafeScaler()
        self.is_fitted = False

    def fit(self, x_5m, x_15m, x_1h):

        logger.info("[Scaler] Fitting multi-timeframe scaler")

        x = np.concatenate(
            [
                x_5m.reshape(-1, x_5m.shape[-1]),
                x_15m.reshape(-1, x_15m.shape[-1]),
                x_1h.reshape(-1, x_1h.shape[-1]),
            ],
            axis=0,
        )

        self.scaler.fit(x)
        self.is_fitted = True

        logger.info(f"[Scaler] Fit complete | shape={x.shape}")

    def transform(self, x):
        if not self.is_fitted:
            raise RuntimeError("Scaler not fitted")

        shape = x.shape
        x = x.reshape(-1, shape[-1])
        x = self.scaler.transform(x)
        return x.reshape(shape)

    def save(self, path):
        logger.info(f"[Scaler] Saving → {path}")
        self.scaler.save(path)

    def load(self, path):
        logger.info(f"[Scaler] Loading ← {path}")
        self.scaler = LeakageSafeScaler.load(path)
        self.is_fitted = True