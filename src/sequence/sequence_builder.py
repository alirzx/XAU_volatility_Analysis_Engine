# ============================================================
# XAUUSD SEQUENCE BUILDER
# PRODUCTION-GRADE TIME SERIES GENERATOR
# ============================================================

import numpy as np
import pandas as pd
from pathlib import Path

from dataclasses import dataclass
from typing import Dict, Tuple

# ============================================================
# CONFIG
# ============================================================

@dataclass
class SequenceConfig:
    sequence_length: int = 72   # FIXED WINDOW
    horizon: int = 24
    train_ratio: float = 0.7
    val_ratio: float = 0.15


# ============================================================
# SEQUENCE BUILDER
# ============================================================

class SequenceBuilder:

    def __init__(self, config: SequenceConfig):
        self.config = config

    # --------------------------------------------------------
    # CORE WINDOWING FUNCTION
    # --------------------------------------------------------

    def _create_sequences(self, X: np.ndarray, y: np.ndarray):

        seq_len = self.config.sequence_length

        X_seq, y_seq = [], []

        for i in range(seq_len, len(X)):

            X_seq.append(X[i - seq_len:i])
            y_seq.append(y[i])

        return np.array(X_seq), np.array(y_seq)

    # --------------------------------------------------------
    # WALK-FORWARD SPLIT (NO LEAKAGE)
    # --------------------------------------------------------

    def _time_split(self, X, y):

        n = len(X)

        train_end = int(n * self.config.train_ratio)
        val_end = int(n * (self.config.train_ratio + self.config.val_ratio))

        return {
            "train": (X[:train_end], y[:train_end]),
            "val": (X[train_end:val_end], y[train_end:val_end]),
            "test": (X[val_end:], y[val_end:])
        }

    # --------------------------------------------------------
    # MAIN PIPELINE
    # --------------------------------------------------------

    def build_dataset(self, df: pd.DataFrame, target: str):

        # 1. sort by time (CRITICAL)
        df = df.sort_index()

        # 2. drop missing target
        df = df.dropna(subset=[target])

        # 3. separate features/target
        X = df.drop(columns=[target]).values
        y = df[target].values

        # 4. normalize safety check
        if len(df) < self.config.sequence_length + 10:
            raise ValueError("Not enough data for sequence building")

        # 5. create sequences
        X_seq, y_seq = self._create_sequences(X, y)

        # 6. split
        return self._time_split(X_seq, y_seq)


# ============================================================
# STANDALONE TEST RUN (FIXED)
# ============================================================

if __name__ == "__main__":

    print("\n[LOADING FEATURED DATASET]")

    DATA_PATH = Path(
        r"D:\Soorin\AI_Trading_Platform\XAU_Volatility_Forecasting\data\processed\xauusd_featured.parquet"
    )

    df = pd.read_parquet(DATA_PATH)

    TARGET = "future_vol_24"

    print("SHAPE:", df.shape)
    print("TARGET CHECK:", TARGET in df.columns)

    config = SequenceConfig(
        sequence_length=72,
        horizon=24
    )

    builder = SequenceBuilder(config)

    dataset = builder.build_dataset(df, TARGET)

    print("\n[SEQUENCE OUTPUT SHAPES]")

    for split_name, (X, y) in dataset.items():
        print(f"\n{split_name.upper()}")
        print("X:", X.shape)
        print("y:", y.shape)

    print("\nSEQUENCE BUILD COMPLETE")