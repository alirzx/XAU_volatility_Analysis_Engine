import json
import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.api.config import settings
from src.model_registry.registry import get_production_registry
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
        try:
            document = get_production_registry().load()
            return sorted(document.models.keys())
        except Exception:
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
        if not model_name:
            model_name = get_production_registry().champion_name()

        try:
            registered = get_production_registry().model(model_name)
            path = Path(registered.bundle_path)
        except Exception:
            path = self.artifact_root / model_name

        if not path.exists():
            raise FileNotFoundError(f"Model bundle not found: {path}")

        return path

    def load_metadata(self, model_name: str) -> Dict[str, Any]:
        return _load_json(self.bundle_dir(model_name) / "metadata.json")

    def model_hash(self, model_name: str) -> Optional[str]:
        bundle_dir = self.bundle_dir(model_name)
        metadata = self.load_metadata(model_name)
        checkpoint_ref = metadata.get("checkpoint", "model.pt")
        checkpoint_path = bundle_dir / checkpoint_ref

        if not checkpoint_path.exists():
            return None

        digest = hashlib.sha256()
        with open(checkpoint_path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)

        return digest.hexdigest()

    def load_metrics(self, model_name: str) -> Optional[Dict[str, Any]]:
        path = self.evaluation_root / model_name / "validation" / "metrics.json"

        if not path.exists():
            return None

        return _load_json(path)

    def list_models(self) -> List[Dict[str, Any]]:
        models = []
        production_registry = None
        champion = None

        try:
            production_registry = get_production_registry().load()
            champion = production_registry.champion
        except Exception as exc:
            logger.warning(f"Production registry unavailable: {exc}")

        for name in self.list_model_names():
            metadata = self.load_metadata(name)
            registered = (
                production_registry.models.get(name)
                if production_registry and name in production_registry.models
                else None
            )
            models.append({
                "name": name,
                "model_type": metadata.get("model_type", "unknown"),
                "status": registered.status if registered else "unregistered",
                "is_default": name == champion,
                "bundle_path": str(self.bundle_dir(name)),
                "model_version": metadata.get("model_version") or metadata.get("created_at"),
                "model_hash": self.model_hash(name),
                "metrics": self.load_metrics(name),
            })

        return models


@lru_cache(maxsize=1)
def get_registry() -> ModelRegistry:
    registry = ModelRegistry()
    logger.info(f"Initialized model registry: {registry.artifact_root}")
    return registry
