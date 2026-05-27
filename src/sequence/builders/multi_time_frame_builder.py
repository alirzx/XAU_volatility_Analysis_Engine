import json
import gc
import shutil
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.utils.logger import get_logger
from src.utils.config import load_yaml

logger = get_logger()

TARGET_HORIZON = 48


@dataclass
class SequenceConfig:
    window_5m: int = 64
    window_15m: int = 32
    window_1h: int = 16
    anchor_stride_5m: int = 12
    master_timeframe: str = "5m"
    target_column: str = "y"

    def as_dict(self):
        return {
            "window_5m": self.window_5m,
            "window_15m": self.window_15m,
            "window_1h": self.window_1h,
            "anchor_stride_5m": self.anchor_stride_5m,
            "master_timeframe": self.master_timeframe,
            "target_column": self.target_column,
        }


class MultiTimeframeSequenceBuilder:

    def __init__(self, cfg):
        self.cfg = cfg

    def _features(self, df):
        return [c for c in df.columns if c != self.cfg.target_column]

    def _arrays(self, df):
        return df[self._features(df)].to_numpy(np.float32)

    @staticmethod
    def _window_before_anchor(values, index, anchor, window):
        end = index.searchsorted(anchor, side="left")
        start = end - window

        if start < 0:
            return None

        return values[start:end]

    def build(self, f5, f15, f1h):
        feature_columns = self._features(f5)

        self._validate_feature_contract(feature_columns, f15, "15m")
        self._validate_feature_contract(feature_columns, f1h, "1h")

        if self.cfg.target_column not in f5.columns:
            raise KeyError(f"Missing target column: {self.cfg.target_column}")

        f5_values = f5[feature_columns].to_numpy(np.float32)
        f15_values = f15[feature_columns].to_numpy(np.float32)
        f1h_values = f1h[feature_columns].to_numpy(np.float32)

        target_values = f5[self.cfg.target_column].to_numpy(np.float32)

        X5, X15, X1H, Y, timestamps = [], [], [], [], []

        logger.info(
            "Building causal multi-timeframe sequences | "
            f"windows={self.cfg.as_dict()} | features={len(feature_columns)}"
        )

        for i, anchor in enumerate(tqdm(f5.index, desc="Building sequences")):
            target = target_values[i]

            if pd.isna(target):
                continue

            x5 = self._window_before_anchor(
                f5_values,
                f5.index,
                anchor,
                self.cfg.window_5m,
            )
            x15 = self._window_before_anchor(
                f15_values,
                f15.index,
                anchor,
                self.cfg.window_15m,
            )
            x1h = self._window_before_anchor(
                f1h_values,
                f1h.index,
                anchor,
                self.cfg.window_1h,
            )

            if x5 is None or x15 is None or x1h is None:
                continue

            X5.append(x5)
            X15.append(x15)
            X1H.append(x1h)
            Y.append(target)
            timestamps.append(anchor.isoformat())

        return (
            np.array(X5, np.float32),
            np.array(X15, np.float32),
            np.array(X1H, np.float32),
            np.array(Y, np.float32),
            np.array(timestamps),
            feature_columns,
        )

    def build_to_disk(self, f5, f15, f1h, output_dir: Path, target_horizon: int):
        feature_columns = self._features(f5)

        self._validate_feature_contract(feature_columns, f15, "15m")
        self._validate_feature_contract(feature_columns, f1h, "1h")

        output_dir.mkdir(parents=True, exist_ok=True)
        work_dir = output_dir / "_sequence_build_tmp"

        if work_dir.exists():
            shutil.rmtree(work_dir)

        work_dir.mkdir(parents=True, exist_ok=True)

        f5_values = f5[feature_columns].to_numpy(np.float32, copy=False)
        f15_values = f15[feature_columns].to_numpy(np.float32, copy=False)
        f1h_values = f1h[feature_columns].to_numpy(np.float32, copy=False)
        target_values = f5[self.cfg.target_column].to_numpy(np.float32, copy=False)

        anchor_indices = np.arange(
            0,
            len(f5.index),
            self.cfg.anchor_stride_5m,
            dtype=np.int64,
        )

        logger.info(
            "Counting valid sequence anchors | "
            f"candidate_anchors={len(anchor_indices):,} | "
            f"stride_5m={self.cfg.anchor_stride_5m}"
        )

        valid_anchor_indices = []

        for i in tqdm(anchor_indices, desc="Counting sequences"):
            anchor = f5.index[i]

            if pd.isna(target_values[i]):
                continue

            if not self._has_window(f5.index, anchor, self.cfg.window_5m):
                continue

            if not self._has_window(f15.index, anchor, self.cfg.window_15m):
                continue

            if not self._has_window(f1h.index, anchor, self.cfg.window_1h):
                continue

            valid_anchor_indices.append(i)

        n_samples = len(valid_anchor_indices)

        if n_samples == 0:
            raise RuntimeError("Sequence builder produced zero samples")

        n_features = len(feature_columns)

        logger.info(
            "Allocating disk-backed sequence arrays | "
            f"samples={n_samples:,} | features={n_features}"
        )

        x_5m = np.lib.format.open_memmap(
            work_dir / "x_5m.npy",
            mode="w+",
            dtype=np.float32,
            shape=(n_samples, self.cfg.window_5m, n_features),
        )
        x_15m = np.lib.format.open_memmap(
            work_dir / "x_15m.npy",
            mode="w+",
            dtype=np.float32,
            shape=(n_samples, self.cfg.window_15m, n_features),
        )
        x_1h = np.lib.format.open_memmap(
            work_dir / "x_1h.npy",
            mode="w+",
            dtype=np.float32,
            shape=(n_samples, self.cfg.window_1h, n_features),
        )
        y = np.lib.format.open_memmap(
            work_dir / "y.npy",
            mode="w+",
            dtype=np.float32,
            shape=(n_samples,),
        )

        timestamps = []

        for out_i, source_i in enumerate(
            tqdm(valid_anchor_indices, desc="Writing sequences")
        ):
            anchor = f5.index[source_i]

            x_5m[out_i] = self._window_before_anchor(
                f5_values,
                f5.index,
                anchor,
                self.cfg.window_5m,
            )
            x_15m[out_i] = self._window_before_anchor(
                f15_values,
                f15.index,
                anchor,
                self.cfg.window_15m,
            )
            x_1h[out_i] = self._window_before_anchor(
                f1h_values,
                f1h.index,
                anchor,
                self.cfg.window_1h,
            )
            y[out_i] = target_values[source_i]
            timestamps.append(anchor.isoformat())

            if out_i > 0 and out_i % 10000 == 0:
                x_5m.flush()
                x_15m.flush()
                x_1h.flush()
                y.flush()
                gc.collect()

        x_5m.flush()
        x_15m.flush()
        x_1h.flush()
        y.flush()

        np.save(work_dir / "timestamps.npy", np.asarray(timestamps))

        shapes = {
            "x_5m": [n_samples, self.cfg.window_5m, n_features],
            "x_15m": [n_samples, self.cfg.window_15m, n_features],
            "x_1h": [n_samples, self.cfg.window_1h, n_features],
            "y": [n_samples],
        }

        save_sequence_metadata(
            output_dir=work_dir,
            feature_columns=feature_columns,
            sequence_config=self.cfg,
            target_horizon=target_horizon,
            shapes=shapes,
        )

        del x_5m, x_15m, x_1h, y
        gc.collect()

        for artifact_name in [
            "x_5m.npy",
            "x_15m.npy",
            "x_1h.npy",
            "y.npy",
            "timestamps.npy",
            "metadata.json",
            "feature_columns.json",
        ]:
            source = work_dir / artifact_name
            target = output_dir / artifact_name
            source.replace(target)

        shutil.rmtree(work_dir)

        logger.info(
            "Disk-backed sequence build completed | "
            f"samples={n_samples:,} | output={output_dir}"
        )

        return shapes

    @staticmethod
    def _has_window(index, anchor, window):
        end = index.searchsorted(anchor, side="left")
        return end >= window

    @staticmethod
    def _validate_feature_contract(feature_columns, df, timeframe):
        missing = [c for c in feature_columns if c not in df.columns]

        if missing:
            raise ValueError(
                f"Feature contract mismatch for {timeframe}: {missing}"
            )


def _read_features(feature_dir: Path, timeframe: str) -> pd.DataFrame:
    path = feature_dir / timeframe / f"features_{timeframe}.parquet"

    if not path.exists():
        raise FileNotFoundError(f"Missing feature file: {path}")

    df = pd.read_parquet(path).sort_index()

    logger.info(
        f"Loaded features | timeframe={timeframe} | "
        f"shape={df.shape} | start={df.index.min()} | end={df.index.max()}"
    )

    return df


def save_sequence_artifacts(
    output_dir: Path,
    x_5m: np.ndarray,
    x_15m: np.ndarray,
    x_1h: np.ndarray,
    y: np.ndarray,
    timestamps: np.ndarray,
    feature_columns,
    sequence_config: SequenceConfig,
    target_horizon: int,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / "x_5m.npy", x_5m)
    np.save(output_dir / "x_15m.npy", x_15m)
    np.save(output_dir / "x_1h.npy", x_1h)
    np.save(output_dir / "y.npy", y)
    np.save(output_dir / "timestamps.npy", timestamps)

    metadata = {
        "sequence_config": sequence_config.as_dict(),
        "target": {
            "column": sequence_config.target_column,
            "type": "log_relative_future_realized_volatility",
            "horizon_bars": target_horizon,
            "master_timeframe": sequence_config.master_timeframe,
            "horizon_minutes": target_horizon * 5,
        },
        "feature_columns": list(feature_columns),
        "shapes": {
            "x_5m": list(x_5m.shape),
            "x_15m": list(x_15m.shape),
            "x_1h": list(x_1h.shape),
            "y": list(y.shape),
        },
    }

    with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    with open(output_dir / "feature_columns.json", "w", encoding="utf-8") as f:
        json.dump(list(feature_columns), f, indent=4)

    logger.info(
        "Saved sequence artifacts | "
        f"x_5m={x_5m.shape} | x_15m={x_15m.shape} | "
        f"x_1h={x_1h.shape} | y={y.shape} | output={output_dir}"
    )


def save_sequence_metadata(
    output_dir: Path,
    feature_columns,
    sequence_config: SequenceConfig,
    target_horizon: int,
    shapes,
):
    metadata = {
        "sequence_config": sequence_config.as_dict(),
        "target": {
            "column": sequence_config.target_column,
            "type": "log_relative_future_realized_volatility",
            "horizon_bars": target_horizon,
            "master_timeframe": sequence_config.master_timeframe,
            "horizon_minutes": target_horizon * 5,
        },
        "feature_columns": list(feature_columns),
        "shapes": shapes,
        "storage": {
            "format": "npy_memmap",
            "dtype": "float32",
        },
    }

    with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    with open(output_dir / "feature_columns.json", "w", encoding="utf-8") as f:
        json.dump(list(feature_columns), f, indent=4)

    logger.info(f"Saved sequence metadata: {output_dir / 'metadata.json'}")


def run():
    data_config = load_yaml("configs/data/data_config.yaml")
    feature_config = load_yaml("configs/volatility/volatility_features.yaml")

    feature_dir = Path(data_config["paths"]["feature_dir"])
    sequence_dir = Path(data_config["paths"]["sequence_dir"])

    cfg = SequenceConfig()
    builder = MultiTimeframeSequenceBuilder(cfg)

    f5 = _read_features(feature_dir, "5m")
    f15 = _read_features(feature_dir, "15m")
    f1h = _read_features(feature_dir, "1h")

    target_horizon = feature_config["targets"]["future_horizons"][0]

    builder.build_to_disk(
        f5=f5,
        f15=f15,
        f1h=f1h,
        output_dir=sequence_dir,
        target_horizon=target_horizon,
    )


if __name__ == "__main__":
    run()
