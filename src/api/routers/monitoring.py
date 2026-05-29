from fastapi import APIRouter, HTTPException, Query

from src.monitoring.reports import drift_report, live_monitoring_report, performance_report
from src.storage.prediction_repository import get_prediction_repository


router = APIRouter(prefix="/monitoring", tags=["monitoring"])


@router.get("/live")
def live(limit: int = Query(default=500, ge=1, le=5000)):
    try:
        return live_monitoring_report(limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/drift")
def drift(limit: int = Query(default=500, ge=1, le=5000)):
    try:
        return drift_report(limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/performance")
def performance(limit: int = Query(default=500, ge=1, le=5000)):
    try:
        return performance_report(limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/label-status")
def label_status():
    try:
        return get_prediction_repository().label_status()
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
