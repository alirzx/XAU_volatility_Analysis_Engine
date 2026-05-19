import pandas as pd


class MarketDataCleaner:
    @staticmethod
    def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
        df.columns = [column.strip().lower() for column in df.columns]

        return df

    @staticmethod
    def parse_datetime(
        df: pd.DataFrame,
        column_name: str = "timestamp",
    ) -> pd.DataFrame:
        df[column_name] = pd.to_datetime(df[column_name], utc=True)

        df = df.sort_values(column_name)
        df = df.set_index(column_name)

        return df

    @staticmethod
    def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
        return df[~df.index.duplicated(keep="first")]

    @staticmethod
    def enforce_numeric(df: pd.DataFrame) -> pd.DataFrame:
        numeric_columns = [
            "open",
            "high",
            "low",
            "close",
            "volume",
        ]

        for column in numeric_columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

        return df