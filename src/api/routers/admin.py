from fastapi import APIRouter, HTTPException

from src.api.schemas import ReloadResponse, WarmupResponse
from src.api.services.model_loader import get_model_service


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
