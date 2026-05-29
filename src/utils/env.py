from pathlib import Path
import os


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"


def load_dotenv(path: Path | str = DEFAULT_ENV_PATH, override: bool = False) -> None:
    env_path = Path(path)
    if not env_path.exists():
        return

    with open(env_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if (
                "#" in value
                and not value.startswith('"')
                and not value.startswith("'")
            ):
                value = value.split("#", 1)[0].strip()
            value = value.strip('"').strip("'")

            if not key:
                continue

            if override or key not in os.environ:
                os.environ[key] = value


def env_str(name: str, default: str) -> str:
    return os.getenv(name, default)


def env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return int(value)


def env_optional(name: str) -> str | None:
    value = os.getenv(name)
    if value is None or value == "":
        return None
    return value


def env_path(name: str, default: str | Path) -> Path:
    return Path(os.getenv(name, str(default)))
