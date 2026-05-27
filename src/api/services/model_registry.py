import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.api.config import settings
from src.utils.logger import get_logger


logger = get_logger()


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class ModelRegistry:
    def __init__(
        self,
        artifact_root: Path = settings.artifact_root,
        evaluation_root: Path = settings.evaluation_root,
    ):
        self.artifact_root = Path(artifact_root)
        self.evaluation_root = Path(evaluation_root)

    def list_model_names(self) -> List[str]:
        if not self.artifact_root.exists():
            return []

        return sorted(
            [
                p.name
                for p in self.artifact_root.iterdir()
                if p.is_dir() and (p / "metadata.json").exists()
            ]
        )

    def bundle_dir(self, model_name: str) -> Path:
        model_name = model_name or settings.default_model
        path = self.artifact_root / model_name

        if not path.exists():
            raise FileNotFoundError(f"Model bundle not found: {path}")

        return path

    def load_metadata(self, model_name: str) -> Dict[str, Any]:
        return _load_json(self.bundle_dir(model_name) / "metadata.json")

    def load_metrics(self, model_name: str) -> Optional[Dict[str, Any]]:
        path = self.evaluation_root / model_name / "validation" / "metrics.json"

        if not path.exists():
            return None

        return _load_json(path)

    def list_models(self) -> List[Dict[str, Any]]:
        models = []

        for name in self.list_model_names():
            metadata = self.load_metadata(name)
            models.append({
                "name": name,
                "model_type": metadata.get("model_type", "unknown"),
                "is_default": name == settings.default_model,
                "bundle_path": str(self.bundle_dir(name)),
                "metrics": self.load_metrics(name),
            })

        return models


@lru_cache(maxsize=1)
def get_registry() -> ModelRegistry:
    registry = ModelRegistry()
    logger.info(f"Initialized model registry: {registry.artifact_root}")
    return registry
