from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.utils.logger import get_logger
from src.features.targets.volatility_targets import VolatilityTargets

logger = get_logger()

TARGET_HORIZON = 48


@dataclass
class SequenceConfig:
    window_5m: int = 64
    window_15m: int = 32
    window_1h: int = 16


class MultiTimeframeSequenceBuilder:

    def __init__(self, cfg):
        self.cfg = cfg

    def _features(self, df):
        return [c for c in df.columns if c != "y"]

    def _arrays(self, df):
        return df[self._features(df)].to_numpy(np.float32)

    def build(self, f5, f15, f1h):

        # -------- ALIGN INDEX --------
        idx = f5.index.intersection(f15.index).intersection(f1h.index)

        f5, f15, f1h = f5.loc[idx], f15.loc[idx], f1h.loc[idx]

        x5, x15, x1h = self._arrays(f5), self._arrays(f15), self._arrays(f1h)

        y = f5["y"].to_numpy(np.float32)

        max_w = max(self.cfg.window_5m, self.cfg.window_15m, self.cfg.window_1h)

        X5, X15, X1H, Y = [], [], [], []

        for i in tqdm(range(len(idx))):

            if i < max_w:
                continue

            if np.isnan(y[i]):
                continue

            X5.append(x5[i-self.cfg.window_5m:i])
            X15.append(x15[i-self.cfg.window_15m:i])
            X1H.append(x1h[i-self.cfg.window_1h:i])
            Y.append(y[i])

        return (
            np.array(X5, np.float32),
            np.array(X15, np.float32),
            np.array(X1H, np.float32),
            np.array(Y, np.float32),
        )