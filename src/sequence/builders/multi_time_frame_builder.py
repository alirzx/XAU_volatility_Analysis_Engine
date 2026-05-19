from dataclasses import dataclass

import numpy as np


@dataclass
class SequenceSample:
    x_5m: np.ndarray
    x_15m: np.ndarray
    x_1h: np.ndarray
    target: float
    timestamp: str


class MultiTimeframeSequenceBuilder:
    def __init__(
        self,
        window_5m: int,
        window_15m: int,
        window_1h: int,
    ):
        self.window_5m = window_5m
        self.window_15m = window_15m
        self.window_1h = window_1h

    def build_sample(
        self,
        features_5m,
        features_15m,
        features_1h,
        target_series,
        current_timestamp,
    ):
        x_5m = features_5m.loc[:current_timestamp].tail(self.window_5m)
        x_15m = features_15m.loc[:current_timestamp].tail(self.window_15m)
        x_1h = features_1h.loc[:current_timestamp].tail(self.window_1h)

        target = target_series.loc[current_timestamp]

        return SequenceSample(
            x_5m=x_5m.values,
            x_15m=x_15m.values,
            x_1h=x_1h.values,
            target=float(target),
            timestamp=str(current_timestamp),
        )