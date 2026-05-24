import pandas as pd
from src.utils.logger import get_logger

logger = get_logger()

REQUIRED_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
]


class SchemaValidator:

    @staticmethod
    def validate_columns(df: pd.DataFrame):
        if df is None or df.empty:
            raise ValueError("SchemaValidator: input dataframe is empty")

        logger.info(
            f"[SchemaValidator] Validating schema | rows={len(df)} | cols={len(df.columns)}"
        )

        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]

        if missing:
            logger.error(f"[SchemaValidator] Missing columns: {missing}")
            raise ValueError(f"Missing required columns: {missing}")

        logger.info("[SchemaValidator] Schema validation PASSED")