from fastapi import APIRouter, HTTPException

from src.model_registry.registry import get_production_registry


router = APIRouter(prefix="/registry", tags=["registry"])


@router.get("")
def registry_document():
    try:
        return get_production_registry().load().model_dump()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/champion")
def registry_champion():
    try:
        registry = get_production_registry()
        document = registry.load()
        champion = registry.champion()
        return {
            "name": document.champion,
            "candidate": document.candidate,
            "updated_at": document.updated_at,
            "promotion_reason": document.promotion_reason,
            "model": champion.model_dump(),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
