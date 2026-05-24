from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.utils.logger import get_logger
from src.features.targets.volatility_targets import VolatilityTargets

logger = get_logger()

TARGET_HORIZON = 48


# =========================================================
# CONFIG
# =========================================================
@dataclass
class SequenceConfig:
    window_5m: int = 64
    window_15m: int = 32
    window_1h: int = 16


# =========================================================
# BUILDER
# =========================================================
class MultiTimeframeSequenceBuilder:

    def __init__(self, cfg: SequenceConfig):
        self.cfg = cfg

    # -----------------------------------------------------
    @staticmethod
    def _feature_columns(df: pd.DataFrame):
        return [c for c in df.columns if not c.startswith("target_")]

    # -----------------------------------------------------
    def _prepare_arrays(self, df: pd.DataFrame, window: int):
        """
        Convert dataframe → numpy for fast slicing
        """
        cols = self._feature_columns(df)
        arr = df[cols].to_numpy(np.float32)
        return arr, cols

    # -----------------------------------------------------
    def _build_target_vectorized(self, df_5m: pd.DataFrame):
        """
        Precompute target ONCE (massive speed gain)
        """
        if "log_return" not in df_5m.columns:
            raise ValueError("log_return missing in 5m dataset")

        return VolatilityTargets.relative_future_volatility(
            returns=df_5m["log_return"],
            horizon=TARGET_HORIZON,
        ).to_numpy(dtype=np.float32)

    # -----------------------------------------------------
    def build(self, f5, f15, f1h):

        logger.info("Converting dataframes → numpy arrays")

        x5, c5 = self._prepare_arrays(f5, self.cfg.window_5m)
        x15, c15 = self._prepare_arrays(f15, self.cfg.window_15m)
        x1h, c1h = self._prepare_arrays(f1h, self.cfg.window_1h)

        y = self._build_target_vectorized(f5)

        n = len(f5)

        X5_out = []
        X15_out = []
        X1h_out = []
        Y_out = []

        skipped = 0

        logger.info(f"Total anchors: {n}")

        # =====================================================
        # FAST LOOP (NO PANDAS INSIDE)
        # =====================================================
        for i in tqdm(range(n)):

            if i < max(self.cfg.window_5m,
                       self.cfg.window_15m,
                       self.cfg.window_1h):
                skipped += 1
                continue

            y_i = y[i]
            if np.isnan(y_i):
                skipped += 1
                continue

            x5_i = x5[i - self.cfg.window_5m:i]
            x15_i = x15[i - self.cfg.window_15m:i]
            x1h_i = x1h[i - self.cfg.window_1h:i]

            if (
                x5_i.shape[0] != self.cfg.window_5m or
                x15_i.shape[0] != self.cfg.window_15m or
                x1h_i.shape[0] != self.cfg.window_1h
            ):
                skipped += 1
                continue

            X5_out.append(x5_i)
            X15_out.append(x15_i)
            X1h_out.append(x1h_i)
            Y_out.append(y_i)

            if i % 10000 == 0:
                logger.info(
                    f"i={i} | samples={len(Y_out)} | skipped={skipped}"
                )

        logger.info("Stacking arrays...")

        X5_out = np.array(X5_out, dtype=np.float32)
        X15_out = np.array(X15_out, dtype=np.float32)
        X1h_out = np.array(X1h_out, dtype=np.float32)
        Y_out = np.array(Y_out, dtype=np.float32)

        return X5_out, X15_out, X1h_out, Y_out


# =========================================================
# PIPELINE
# =========================================================
def run_sequence_pipeline():

    logger.info("=" * 80)
    logger.info("FAST MULTI-TIMEFRAME SEQUENCE PIPELINE")
    logger.info("=" * 80)

    f5 = pd.read_parquet("data/features/5m/features_5m.parquet")
    f15 = pd.read_parquet("data/features/15m/features_15m.parquet")
    f1h = pd.read_parquet("data/features/1h/features_1h.parquet")

    logger.info(f"5m: {f5.shape}")
    logger.info(f"15m: {f15.shape}")
    logger.info(f"1h: {f1h.shape}")

    cfg = SequenceConfig()

    builder = MultiTimeframeSequenceBuilder(cfg)

    X5, X15, X1H, y = builder.build(f5, f15, f1h)

    logger.info("=" * 80)
    logger.info("FINAL SHAPES")
    logger.info("=" * 80)

    logger.info(f"X5: {X5.shape}")
    logger.info(f"X15: {X15.shape}")
    logger.info(f"X1H: {X1H.shape}")
    logger.info(f"y: {y.shape}")

    save_dir = Path("data/sequences")
    save_dir.mkdir(parents=True, exist_ok=True)

    np.save(save_dir / "x_5m.npy", X5)
    np.save(save_dir / "x_15m.npy", X15)
    np.save(save_dir / "x_1h.npy", X1H)
    np.save(save_dir / "y.npy", y)

    logger.info("Saved sequences successfully")


if __name__ == "__main__":
    run_sequence_pipeline()