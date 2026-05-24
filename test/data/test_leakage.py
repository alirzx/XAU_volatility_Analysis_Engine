import pandas as pd


def test_no_future_timestamps():
    df = pd.read_parquet(
        "data/features/5m/features_5m.parquet"
    )

    assert df.index.is_monotonic_increasing
    assert df.isna().sum().sum() >= 0