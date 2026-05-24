import pandas as pd
from src.utils.logger import get_logger

logger = get_logger()


class TimeSeriesValidator:

    @staticmethod
    def validate_datetime_index(df: pd.DataFrame):
        if not isinstance(df.index, pd.DatetimeIndex):
            raise TypeError("Index must be pandas.DatetimeIndex")

        logger.info(
            f"[TimeSeriesValidator] Datetime index OK | samples={len(df)}"
        )

    @staticmethod
    def validate_monotonic(df: pd.DataFrame):
        if not df.index.is_monotonic_increasing:
            raise ValueError("Time index is not monotonic increasing")

        logger.info("[TimeSeriesValidator] Monotonic index OK")

    @staticmethod
    def validate_duplicates(df: pd.DataFrame):
        dup = df.index.duplicated().sum()

        if dup > 0:
            raise ValueError(f"Duplicate timestamps detected: {dup}")

        logger.info("[TimeSeriesValidator] No duplicate timestamps")