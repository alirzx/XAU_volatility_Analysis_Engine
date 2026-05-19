from pathlib import Path

import yaml


BASE_DIR = Path(__file__).resolve().parents[2]


def load_yaml(path: str) -> dict:
    config_path = BASE_DIR / path

    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)