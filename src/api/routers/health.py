from fastapi import APIRouter

from src.api.config import settings


router = APIRouter(tags=["health"])


@router.get("/health")
def health():
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.version,
        "default_model": settings.default_model,
    }
