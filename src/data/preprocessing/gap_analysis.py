from dataclasses import dataclass

import pandas as pd


@dataclass
class GapAnalysisResult:
    expected_rows: int
    actual_rows: int
    missing_rows: int
    completeness_ratio: float


class GapAnalyzer:
    @staticmethod
    def analyze(
        df: pd.DataFrame,
        frequency: str,
    ) -> GapAnalysisResult:
        expected_index = pd.date_range(
            start=df.index.min(),
            end=df.index.max(),
            freq=frequency,
            tz="UTC",
        )

        expected_rows = len(expected_index)
        actual_rows = len(df)

        missing_rows = expected_rows - actual_rows

        completeness_ratio = actual_rows / expected_rows

        return GapAnalysisResult(
            expected_rows=expected_rows,
            actual_rows=actual_rows,
            missing_rows=missing_rows,
            completeness_ratio=completeness_ratio,
        )