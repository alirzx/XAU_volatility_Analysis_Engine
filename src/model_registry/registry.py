import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

from src.api.config import settings
from src.model_registry.schemas import (
    ModelRegistryDocument,
    RegisteredModel,
    utc_now_iso,
)
from src.utils.logger import get_logger


logger = get_logger()


class ProductionModelRegistry:
    def __init__(self, registry_path: Path = settings.model_registry_path):
        self.registry_path = Path(registry_path)

    def exists(self) -> bool:
        return self.registry_path.exists()

    def load(self) -> ModelRegistryDocument:
        if not self.registry_path.exists():
            raise FileNotFoundError(
                f"Production model registry not found: {self.registry_path}. "
                "Create artifacts/model_registry/registry.json or set "
                "XAU_MODEL_REGISTRY_PATH."
            )

        with open(self.registry_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        return ModelRegistryDocument.model_validate(payload)

    def save(self, document: ModelRegistryDocument) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.registry_path, "w", encoding="utf-8") as f:
            json.dump(document.model_dump(), f, indent=4)

    def champion_name(self) -> str:
        return self.load().champion

    def candidate_name(self) -> Optional[str]:
        return self.load().candidate

    def champion(self) -> RegisteredModel:
        document = self.load()
        return document.models[document.champion]

    def model(self, model_name: str) -> RegisteredModel:
        document = self.load()
        if model_name not in document.models:
            raise KeyError(f"Model is not registered: {model_name}")
        return document.models[model_name]

    def promote(self, model_name: str, reason: str) -> ModelRegistryDocument:
        document = self.load()
        if model_name not in document.models:
            raise KeyError(f"Cannot promote unregistered model: {model_name}")

        previous = document.champion
        document.previous_champion = previous
        document.champion = model_name
        document.candidate = previous if previous != model_name else document.candidate
        document.promotion_reason = reason
        document.updated_at = utc_now_iso()

        for name, registered in document.models.items():
            if name == document.champion:
                registered.status = "champion"
            elif name == document.candidate:
                registered.status = "candidate"
            elif name in document.archived:
                registered.status = "archived"
            else:
                registered.status = "registered"

        self.save(document)
        get_production_registry.cache_clear()
        logger.info(
            f"Promoted model registry champion | champion={model_name} | "
            f"previous={previous} | reason={reason}"
        )
        return document

    def rollback(self, reason: str) -> ModelRegistryDocument:
        document = self.load()
        if not document.previous_champion:
            raise ValueError("No previous_champion is recorded for rollback")

        rollback_target = document.previous_champion
        return self.promote(rollback_target, reason)


@lru_cache(maxsize=1)
def get_production_registry() -> ProductionModelRegistry:
    registry = ProductionModelRegistry()
    logger.info(f"Initialized production model registry: {registry.registry_path}")
    return registry
