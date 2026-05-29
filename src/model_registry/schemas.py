from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class RegisteredModel(BaseModel):
    status: str
    bundle_path: str
    model_type: str
    target: str
    horizon_bars: int
    horizon_minutes: int
    master_timeframe: str
    feature_count: int
    model_hash: Optional[str] = None
    model_version: Optional[str] = None


class ModelRegistryDocument(BaseModel):
    champion: str
    candidate: Optional[str] = None
    archived: List[str] = Field(default_factory=list)
    updated_at: str
    promotion_reason: str
    previous_champion: Optional[str] = None
    models: Dict[str, RegisteredModel]


class PromotionRequest(BaseModel):
    model_name: str
    reason: str = "Manual promotion"


class RollbackRequest(BaseModel):
    reason: str = "Manual rollback"


class RegistryMutationResponse(BaseModel):
    status: str
    champion: str
    previous_champion: Optional[str] = None
    updated_at: str
    promotion_reason: str


def utc_now_iso() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
