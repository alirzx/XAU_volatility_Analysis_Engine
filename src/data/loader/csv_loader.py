from pathlib import Path

import pandas as pd

from src.utils.logger import get_logger


logger = get_logger()


class XAUCsvLoader:
    def __init__(self, raw_dir: Path):
        self.raw_dir = raw_dir

    def load_csv(self, file_name: str) -> pd.DataFrame:
        file_path = self.raw_dir / file_name

        logger.info(f"Loading file: {file_path}")

        df = pd.read_csv(file_path, sep=";")

        return df