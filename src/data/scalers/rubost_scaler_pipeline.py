import numpy as np
from src.preprocessing.scaling import LeakageSafeScaler


class MultiTimeframeScalerPipeline:

    def __init__(self):
        self.scaler = LeakageSafeScaler()

    def fit(self, x_5m, x_15m, x_1h):

        x = np.concatenate([
            x_5m.reshape(-1, x_5m.shape[-1]),
            x_15m.reshape(-1, x_15m.shape[-1]),
            x_1h.reshape(-1, x_1h.shape[-1]),
        ], axis=0)

        self.scaler.fit(x)

    def transform(self, x):

        orig_shape = x.shape
        x = x.reshape(-1, orig_shape[-1])
        x = self.scaler.transform(x)
        return x.reshape(orig_shape)

    def save(self, path):
        self.scaler.save(path)

    def load(self, path):
        self.scaler = LeakageSafeScaler.load(path)