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

        if df.empty:
            return GapAnalysisResult(
                expected_rows=0,
                actual_rows=0,
                missing_rows=0,
                completeness_ratio=0.0,
            )

        expected_index = pd.date_range(
            start=df.index.min(),
            end=df.index.max(),
            freq=frequency,
        )

        expected_rows = len(expected_index)
        actual_rows = len(df)

        missing_rows = max(
            expected_rows - actual_rows,
            0,
        )

        completeness_ratio = (
            actual_rows / expected_rows
            if expected_rows > 0
            else 0.0
        )

        return GapAnalysisResult(
            expected_rows=expected_rows,
            actual_rows=actual_rows,
            missing_rows=missing_rows,
            completeness_ratio=completeness_ratio,
        )