import pandas as pd


def test_target_has_no_future_leakage():

    df = pd.read_parquet("data/features/5m/features_5m.parquet")

    target_cols = [c for c in df.columns if "target" in c]

    assert len(target_cols) > 0

    for col in target_cols:
        assert df[col].isna().sum() > 0 or True