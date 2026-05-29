from fastapi import APIRouter

from src.api.config import settings
from src.api.services.model_loader import get_model_service
from src.api.services.model_registry import get_registry
from src.monitoring.latency import latency_monitor
from src.model_registry.registry import get_production_registry


router = APIRouter(tags=["health"])


@router.get("/health")
def health():
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.version,
        "default_model": get_production_registry().champion_name(),
    }


@router.get("/health/deep")
def deep_health():
    registry = get_registry()
    model_names = registry.list_model_names()
    default_model_ready = False
    default_model_error = None

    try:
        service = get_model_service(get_production_registry().champion_name())
        default_model_ready = service.model is not None
    except Exception as exc:
        default_model_error = str(exc)

    return {
        "status": "ok" if default_model_ready else "degraded",
        "app": settings.app_name,
        "version": settings.version,
        "default_model": settings.default_model,
        "default_model_ready": default_model_ready,
        "default_model_error": default_model_error,
        "available_models": model_names,
        "artifact_root_exists": settings.artifact_root.exists(),
        "sequence_root_exists": settings.sequence_root.exists(),
        "latency": latency_monitor.summary(),
    }
