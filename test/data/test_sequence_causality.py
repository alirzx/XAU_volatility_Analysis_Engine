from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def test_sequence_anchor_uses_only_prior_feature_rows():
    features_path = Path("data/features/5m/features_5m.parquet")
    timestamps_path = Path("data/sequences/timestamps.npy")

    if not features_path.exists() or not timestamps_path.exists():
        pytest.skip("Feature or sequence timestamp artifacts are not available")

    features = pd.read_parquet(features_path)
    timestamps = np.load(timestamps_path, mmap_mode="r")

    for raw_anchor in [timestamps[0], timestamps[len(timestamps) // 2], timestamps[-1]]:
        anchor = pd.Timestamp(str(raw_anchor))
        if anchor.tzinfo is None:
            anchor = anchor.tz_localize("UTC")
        else:
            anchor = anchor.tz_convert("UTC")

        end = features.index.searchsorted(anchor, side="left")
        assert end >= 64
        assert features.index[end - 1] < anchor


def test_split_indices_are_chronological_and_non_overlapping():
    split_dir = Path("data/splits")
    required = [
        split_dir / "train_idx.npy",
        split_dir / "val_idx.npy",
        split_dir / "test_idx.npy",
    ]

    if not all(path.exists() for path in required):
        pytest.skip("Split artifacts are not available")

    train = np.load(required[0])
    val = np.load(required[1])
    test = np.load(required[2])

    assert train.max() < val.min()
    assert val.max() < test.min()
    assert len(set(train).intersection(val)) == 0
    assert len(set(val).intersection(test)) == 0
    assert len(set(train).intersection(test)) == 0
