from src.model_registry.registry import get_production_registry
from src.model_registry.schemas import ModelRegistryDocument


def promote_model(model_name: str, reason: str) -> ModelRegistryDocument:
    return get_production_registry().promote(model_name=model_name, reason=reason)


def rollback_champion(reason: str) -> ModelRegistryDocument:
    return get_production_registry().rollback(reason=reason)
