import pandas as pd


class TimeSeriesValidator:
    @staticmethod
    def validate_datetime_index(df: pd.DataFrame):
        if not isinstance(df.index, pd.DatetimeIndex):
            raise TypeError("DataFrame index must be DatetimeIndex")

    @staticmethod
    def validate_monotonic(df: pd.DataFrame):
        if not df.index.is_monotonic_increasing:
            raise ValueError("Datetime index is not monotonic")

    @staticmethod
    def validate_duplicates(df: pd.DataFrame):
        duplicated_count = df.index.duplicated().sum()

        if duplicated_count > 0:
            raise ValueError(
                f"Duplicate timestamps detected: {duplicated_count}"
            )