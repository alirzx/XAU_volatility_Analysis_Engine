from fastapi import APIRouter, HTTPException

from src.api.schemas import ModelMetadataResponse, ModelSummary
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
        metadata=service.metadata,
        target_spec=service.target_spec,
        feature_columns=service.feature_columns,
        metrics=service.metrics,
    )
