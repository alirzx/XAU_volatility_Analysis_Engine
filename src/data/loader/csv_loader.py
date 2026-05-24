from pathlib import Path

import pandas as pd

from src.utils.logger import get_logger


logger = get_logger()


class XAUCsvLoader:

    def __init__(
        self,
        raw_dir: Path,
        separator: str = ";",
    ):
        self.raw_dir = Path(raw_dir)
        self.separator = separator

    def load_csv(
        self,
        file_name: str,
    ) -> pd.DataFrame:

        file_path = self.raw_dir / file_name

        if not file_path.exists():
            raise FileNotFoundError(
                f"CSV file not found: {file_path}"
            )

        logger.info(f"Loading CSV file: {file_path}")

        df = pd.read_csv(
            file_path,
            sep=self.separator,
            low_memory=False,
        )

        if df.empty:
            raise ValueError(
                f"Loaded empty dataframe: {file_path}"
            )

        # remove duplicated column names
        df = df.loc[:, ~df.columns.duplicated()]

        logger.info(
            f"Loaded dataframe shape: {df.shape}"
        )

        logger.info(
            f"Columns detected: {list(df.columns)}"
        )

        missing_ratio = (
            df.isna()
            .mean()
            .sort_values(ascending=False)
        )

        logger.info(
            f"Missing value ratios:\n{missing_ratio}"
        )

        return df