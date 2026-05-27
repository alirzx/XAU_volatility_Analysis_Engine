from dataclasses import dataclass
import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger()


# =========================================================
# GAP ANALYSIS (kept + improved slightly)
# =========================================================
@dataclass
class GapAnalysisResult:
    expected_rows: int
    actual_rows: int
    missing_rows: int
    completeness_ratio: float


class GapAnalyzer:

    @staticmethod
    def analyze(df: pd.DataFrame, frequency: str) -> GapAnalysisResult:

        if len(df) == 0:
            logger.warning("Gap analysis received empty dataframe")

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

        # FX / XAU cleanup (remove weekends)
        expected_index = expected_index[expected_index.dayofweek < 5]

        missing = expected_index.difference(df.index)

        expected_rows = len(expected_index)
        actual_rows = len(df)
        missing_rows = len(missing)

        completeness = actual_rows / expected_rows if expected_rows else 0.0

        logger.info(
            "GAP_ANALYSIS | "
            f"expected={expected_rows} | actual={actual_rows} | "
            f"missing={missing_rows} | completeness={completeness:.4f}"
        )

        if missing_rows > 0:
            logger.warning(f"Sample missing timestamps: {list(missing[:5])}")

        return GapAnalysisResult(
            expected_rows=expected_rows,
            actual_rows=actual_rows,
            missing_rows=missing_rows,
            completeness_ratio=completeness,
        )


# =========================================================
# MARKET DATA CLEANER (RESTORED)
# =========================================================
class MarketDataCleaner:

    REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume"]

    # ----------------------------
    @staticmethod
    def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.columns = [c.strip().lower() for c in df.columns]

        logger.info(f"COLUMNS_STANDARDIZED | {list(df.columns)}")
        return df

    # ----------------------------
    @staticmethod
    def parse_datetime(
        df: pd.DataFrame,
        column_name: str = "date",
    ) -> pd.DataFrame:

        df = df.copy()

        if column_name not in df.columns:
            raise ValueError(f"Missing datetime column: {column_name}")

        df[column_name] = pd.to_datetime(
            df[column_name],
            utc=True,
            errors="coerce",
        )

        invalid = df[column_name].isna().sum()

        if invalid > 0:
            logger.warning(f"INVALID_DATETIME_ROWS | count={invalid}")

        df = df.dropna(subset=[column_name])
        df = df.sort_values(column_name)
        df = df.set_index(column_name)

        logger.info(
            f"TIME_RANGE | {df.index.min()} → {df.index.max()}"
        )

        return df

    # ----------------------------
    @staticmethod
    def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:

        before = len(df)
        df = df[~df.index.duplicated(keep="first")]
        after = len(df)

        if before != after:
            logger.warning(f"DUPLICATES_REMOVED | {before - after}")

        return df

    # ----------------------------
    @staticmethod
    def enforce_numeric(df: pd.DataFrame) -> pd.DataFrame:

        df = df.copy()

        for col in MarketDataCleaner.REQUIRED_COLUMNS:

            if col not in df.columns:
                raise ValueError(f"Missing numeric column: {col}")

            df[col] = pd.to_numeric(df[col], errors="coerce")

        nan_counts = df[MarketDataCleaner.REQUIRED_COLUMNS].isna().sum()

        logger.info(f"NUMERIC_NAN_REPORT:\n{nan_counts}")

        return df

    # ----------------------------
    @staticmethod
    def validate_market_structure(df: pd.DataFrame) -> pd.DataFrame:

        df = df.copy()

        high = df["high"]
        low = df["low"]

        invalid_high = high < df[["open", "close", "low"]].max(axis=1)
        invalid_low = low > df[["open", "close", "high"]].min(axis=1)

        invalid = invalid_high | invalid_low

        if invalid.any():
            logger.warning(f"INVALID_OHLC_ROWS | removed={invalid.sum()}")
            df = df.loc[~invalid]

        # negative prices
        neg = (df[MarketDataCleaner.REQUIRED_COLUMNS] <= 0).any(axis=1)

        if neg.any():
            logger.warning(f"NON_POSITIVE_ROWS | removed={neg.sum()}")
            df = df.loc[~neg]

        # inf check
        inf_count = np.isinf(df.select_dtypes(include=np.number)).sum().sum()

        if inf_count > 0:
            logger.warning(f"INF_VALUES_DETECTED | count={inf_count}")

        return df
