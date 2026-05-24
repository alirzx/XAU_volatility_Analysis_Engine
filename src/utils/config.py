from pathlib import Path
import yaml
from src.utils.logger import get_logger

logger = get_logger()

BASE_DIR = Path(__file__).resolve().parents[2]


def load_yaml(path: str) -> dict:
    config_path = BASE_DIR / path

    if not config_path.exists():
        logger.error(f"Config not found: {config_path}")
        raise FileNotFoundError(config_path)

    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    logger.info(f"Loaded config: {config_path}")
    return config