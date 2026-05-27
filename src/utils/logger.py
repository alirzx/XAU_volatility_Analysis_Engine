import sys
from pathlib import Path

from loguru import logger


LOG_DIR = Path("logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

GLOBAL_LOG_PATH = LOG_DIR / "global_pipeline.log"

_CONFIGURED = False


def configure_logger():
    global _CONFIGURED

    if _CONFIGURED:
        return logger

    logger.remove()

    log_format = (
        "{time:YYYY-MM-DD HH:mm:ss.SSS} | "
        "{level:<8} | "
        "{process.name}:{process.id} | "
        "{name}:{function}:{line} | "
        "{message}"
    )

    logger.add(
        sys.stderr,
        level="INFO",
        format=log_format,
        enqueue=True,
    )

    logger.add(
        GLOBAL_LOG_PATH,
        rotation="25 MB",
        retention="30 days",
        level="INFO",
        format=log_format,
        enqueue=True,
        backtrace=True,
        diagnose=False,
    )

    _CONFIGURED = True
    return logger


def get_logger():
    return configure_logger()
