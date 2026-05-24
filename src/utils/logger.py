from pathlib import Path
from loguru import logger

LOG_DIR = Path("logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

# prevent duplicate handlers
if not logger._core.handlers:
    logger.add(
        LOG_DIR / "pipeline.log",
        rotation="10 MB",
        retention="14 days",
        level="INFO",
        format="{time} | {level} | {message}",
    )


def get_logger():
    return logger