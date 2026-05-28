from fastapi import APIRouter, HTTPException

from src.api.schemas import ModelMetadataResponse, ModelSummary, ReloadResponse, WarmupResponse
from src.api.services.model_loader import get_model_service
from src.api.services.model_registry import get_registry


router = APIRouter(prefix="/models", tags=["models"])


@router.get("", response_model=list[ModelSummary])
def list_models():
    return get_registry().list_models()


@router.get("/{model_name}", response_model=ModelMetadataResponse)
def model_metadata(model_name: str):
    try:
        service = get_model_service(model_name)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return ModelMetadataResponse(
        name=service.model_name,
        model_type=service.model_type,
        model_version=service.model_version,
        model_hash=service.model_hash,
        metadata=service.metadata,
        target_spec=service.target_spec,
        feature_columns=service.feature_columns,
        metrics=service.metrics,
    )


@router.post("/{model_name}/warmup", response_model=WarmupResponse)
def warmup_model(model_name: str):
    try:
        service = get_model_service(model_name)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return WarmupResponse(
        model_name=service.model_name,
        status="ready",
        model_version=service.model_version,
        model_hash=service.model_hash,
    )


@router.post("/{model_name}/reload", response_model=ReloadResponse)
def reload_model(model_name: str):
    try:
        get_model_service.cache_clear()
        service = get_model_service(model_name)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return ReloadResponse(
        model_name=service.model_name,
        status="reloaded",
        model_version=service.model_version,
        model_hash=service.model_hash,
    )
