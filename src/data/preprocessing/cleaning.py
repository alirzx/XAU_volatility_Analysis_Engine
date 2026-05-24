from dataclasses import dataclass

import pandas as pd

from src.utils.logger import get_logger


logger = get_logger()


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

            logger.warning(
                "Gap analysis received empty dataframe"
            )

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
            tz=df.index.tz,
        )

        # remove weekends for FX/XAU
        expected_index = expected_index[
            expected_index.dayofweek < 5
        ]

        missing_timestamps = (
            expected_index.difference(df.index)
        )

        expected_rows = len(expected_index)

        actual_rows = len(df)

        missing_rows = len(missing_timestamps)

        completeness_ratio = (
            actual_rows / expected_rows
            if expected_rows > 0
            else 0.0
        )

        logger.info(
            f"Gap analysis completed | "
            f"expected={expected_rows} | "
            f"actual={actual_rows} | "
            f"missing={missing_rows} | "
            f"completeness={completeness_ratio:.4f}"
        )

        if missing_rows > 0:

            logger.warning(
                f"Sample missing timestamps: "
                f"{list(missing_timestamps[:5])}"
            )

        return GapAnalysisResult(
            expected_rows=expected_rows,
            actual_rows=actual_rows,
            missing_rows=missing_rows,
            completeness_ratio=completeness_ratio,
        )