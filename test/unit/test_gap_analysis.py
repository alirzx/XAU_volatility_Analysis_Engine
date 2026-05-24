import pandas as pd
from src.data.preprocessing.gap_analysis import GapAnalyzer


def test_gap_analysis():
    index = pd.date_range(
        start="2025-01-01",
        periods=10,
        freq="5min",
        tz="UTC",
    )

    df = pd.DataFrame(index=index)

    result = GapAnalyzer.analyze(df, frequency="5min")

    assert result.actual_rows == 10
    assert result.completeness_ratio == 1.0