import pandas as pd


def test_no_future_timestamps():
    df = pd.read_parquet(
        "data/features/5m/xau_features.parquet"
    )

    assert df.index.is_monotonic_increasing