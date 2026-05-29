from fastapi import APIRouter, HTTPException

from src.api.schemas import LabelRunRequest, ReloadResponse, WarmupResponse
from src.api.services.model_loader import get_model_service
from src.labeling.jobs import run_delayed_labeling
from src.model_registry.promotion import promote_model, rollback_champion
from src.model_registry.schemas import (
    PromotionRequest,
    RegistryMutationResponse,
    RollbackRequest,
)


router = APIRouter(prefix="/admin", tags=["admin"])


@router.post("/models/{model_name}/warmup", response_model=WarmupResponse)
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


@router.post("/models/{model_name}/reload", response_model=ReloadResponse)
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


@router.post("/registry/promote", response_model=RegistryMutationResponse)
def promote_registry_model(payload: PromotionRequest):
    try:
        document = promote_model(payload.model_name, payload.reason)
        get_model_service.cache_clear()
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return RegistryMutationResponse(
        status="promoted",
        champion=document.champion,
        previous_champion=document.previous_champion,
        updated_at=document.updated_at,
        promotion_reason=document.promotion_reason,
    )


@router.post("/registry/rollback", response_model=RegistryMutationResponse)
def rollback_registry_model(payload: RollbackRequest):
    try:
        document = rollback_champion(payload.reason)
        get_model_service.cache_clear()
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return RegistryMutationResponse(
        status="rolled_back",
        champion=document.champion,
        previous_champion=document.previous_champion,
        updated_at=document.updated_at,
        promotion_reason=document.promotion_reason,
    )


@router.post("/labels/run")
def run_labels(payload: LabelRunRequest):
    try:
        return run_delayed_labeling(limit=payload.limit, provider_name=payload.source)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
