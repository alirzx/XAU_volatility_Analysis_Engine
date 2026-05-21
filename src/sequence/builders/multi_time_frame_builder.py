from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.logger import get_logger


logger = get_logger()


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
        features_5m: pd.DataFrame,
        features_15m: pd.DataFrame,
        features_1h: pd.DataFrame,
        target_series: pd.Series,
        current_timestamp,
    ):

        x_5m = (
            features_5m.loc[:current_timestamp]
            .tail(self.window_5m)
        )

        x_15m = (
            features_15m.loc[:current_timestamp]
            .tail(self.window_15m)
        )

        x_1h = (
            features_1h.loc[:current_timestamp]
            .tail(self.window_1h)
        )

        if (
            len(x_5m) < self.window_5m
            or len(x_15m) < self.window_15m
            or len(x_1h) < self.window_1h
        ):
            return None

        target = target_series.loc[current_timestamp]

        return SequenceSample(
            x_5m=x_5m.values.astype(np.float32),
            x_15m=x_15m.values.astype(np.float32),
            x_1h=x_1h.values.astype(np.float32),
            target=np.float32(target),
            timestamp=str(current_timestamp),
        )


def run_sequence_pipeline():

    logger.info("LOADING FEATURE DATASETS")

    features_5m = pd.read_parquet(
        "data/features/5m/features_5m.parquet"
    )

    features_15m = pd.read_parquet(
        "data/features/15m/features_15m.parquet"
    )

    features_1h = pd.read_parquet(
        "data/features/1h/features_1h.parquet"
    )

    target_column = "target_future_rv_48"

    builder = MultiTimeframeSequenceBuilder(
        window_5m=64,
        window_15m=32,
        window_1h=16,
    )

    common_index = (
        features_5m.index
        .intersection(features_15m.index)
        .intersection(features_1h.index)
    )

    logger.info(
        f"COMMON TIMESTAMPS: {len(common_index)}"
    )

    sequence_samples = []

    for idx, timestamp in enumerate(common_index):

        sample = builder.build_sample(
            features_5m=features_5m,
            features_15m=features_15m,
            features_1h=features_1h,
            target_series=features_5m[target_column],
            current_timestamp=timestamp,
        )

        if sample is not None:
            sequence_samples.append(sample)

        if idx % 5000 == 0:
            logger.info(
                f"Processed {idx}/{len(common_index)} timestamps"
            )

    logger.info(
        f"TOTAL SEQUENCES GENERATED: {len(sequence_samples)}"
    )

    save_dir = Path("data/sequences")
    save_dir.mkdir(parents=True, exist_ok=True)

    x_5m = np.stack(
        [sample.x_5m for sample in sequence_samples]
    )

    x_15m = np.stack(
        [sample.x_15m for sample in sequence_samples]
    )

    x_1h = np.stack(
        [sample.x_1h for sample in sequence_samples]
    )

    y = np.array(
        [sample.target for sample in sequence_samples],
        dtype=np.float32,
    )

    timestamps = np.array(
        [sample.timestamp for sample in sequence_samples]
    )

    np.save(save_dir / "x_5m.npy", x_5m)
    np.save(save_dir / "x_15m.npy", x_15m)
    np.save(save_dir / "x_1h.npy", x_1h)
    np.save(save_dir / "y.npy", y)
    np.save(save_dir / "timestamps.npy", timestamps)

    logger.info("SEQUENCE DATASETS SAVED")

    logger.info(f"x_5m shape: {x_5m.shape}")
    logger.info(f"x_15m shape: {x_15m.shape}")
    logger.info(f"x_1h shape: {x_1h.shape}")
    logger.info(f"y shape: {y.shape}")


if __name__ == "__main__":
    run_sequence_pipeline()


