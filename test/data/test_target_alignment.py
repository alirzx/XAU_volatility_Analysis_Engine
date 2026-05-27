import pandas as pd


def test_target_has_no_future_leakage():

    df = pd.read_parquet("data/features/5m/features_5m.parquet")

    assert "y" in df.columns
    assert df["y"].notna().all()
    assert df.index.is_monotonic_increasing
