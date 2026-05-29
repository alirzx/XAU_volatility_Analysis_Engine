import asyncio
import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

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


@router.get("/stream")
async def forecast_stream(
    symbol: str = "XAUUSD",
    model_name: str = "champion",
    source: str | None = None,
    refresh_buffer: bool = True,
    interval_seconds: float = 60.0,
    iterations: int = 1,
):
    if interval_seconds < 1.0:
        raise HTTPException(status_code=422, detail="interval_seconds must be >= 1")
    if iterations < 0:
        raise HTTPException(status_code=422, detail="iterations must be >= 0")

    async def event_generator():
        emitted = 0
        while iterations == 0 or emitted < iterations:
            try:
                payload = run_live_forecast(
                    symbol=symbol,
                    model_name=model_name,
                    source=source,
                    refresh_buffer=refresh_buffer,
                )
                event = "forecast"
            except Exception as exc:
                payload = {"status": "error", "detail": str(exc)}
                event = "error"

            yield (
                f"event: {event}\n"
                f"data: {json.dumps(payload, default=str, separators=(',', ':'))}\n\n"
            )
            emitted += 1
            if iterations == 0 or emitted < iterations:
                await asyncio.sleep(interval_seconds)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )
