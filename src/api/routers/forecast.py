from fastapi import APIRouter, HTTPException

from src.api.schemas import LiveForecastRequest
from src.api.services.live_forecast import run_live_forecast


router = APIRouter(prefix="/forecast", tags=["forecast"])


@router.post("/live")
def live_forecast(payload: LiveForecastRequest):
    try:
        return run_live_forecast(
            symbol=payload.symbol,
            model_name=payload.model_name,
            source=payload.source,
            refresh_buffer=payload.refresh_buffer,
        )
    except ValueError as exc:
        detail = exc.args[0] if exc.args and isinstance(exc.args[0], dict) else str(exc)
        raise HTTPException(status_code=422, detail=detail) from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
