from fastapi import APIRouter, HTTPException, Query

from src.api.schemas import BufferRefreshRequest
from src.market_data.provider_factory import build_market_data_provider
from src.streaming.stream_state import get_live_stream_state


router = APIRouter(prefix="/market", tags=["market"])


@router.get("/provider/status")
def provider_status(
    source: str | None = Query(default=None),
    symbol: str = Query(default="XAUUSD"),
    timeframe: str = Query(default="5m"),
):
    try:
        provider = build_market_data_provider(source)
        if hasattr(provider, "status"):
            status = provider.status(symbol=symbol, timeframe=timeframe)
            return {
                "status": "ready",
                "source": source,
                "symbol": symbol,
                "timeframe": timeframe,
                **status,
            }
        latest = provider.latest_candle(symbol=symbol, timeframe=timeframe)
        return {
            "status": "ready",
            "source": source,
            "symbol": symbol,
            "timeframe": timeframe,
            "latest_candle": latest.model_dump(mode="json"),
        }
    except Exception as exc:
        return {
            "status": "degraded",
            "source": source,
            "symbol": symbol,
            "timeframe": timeframe,
            "reason": str(exc),
        }


@router.get("/buffer/status")
def buffer_status(
    symbol: str | None = Query(default=None),
    model_name: str | None = Query(default=None),
):
    try:
        return get_live_stream_state().status(symbol=symbol, model_name=model_name)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/buffer/refresh")
def refresh_buffer(payload: BufferRefreshRequest):
    try:
        return get_live_stream_state().refresh(
            symbol=payload.symbol,
            model_name=payload.model_name,
            source=payload.source,
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/buffer/latest")
def latest_buffer_windows(
    symbol: str = Query(default="XAUUSD"),
    model_name: str | None = Query(default="champion"),
):
    try:
        windows, validations = get_live_stream_state().latest_windows(
            symbol=symbol,
            model_name=model_name,
        )
        return {
            "symbol": symbol,
            "model_name": model_name,
            "timeframes": {
                timeframe: {
                    "validation": validations[timeframe].__dict__,
                    "candles": [candle.model_dump(mode="json") for candle in candles],
                }
                for timeframe, candles in windows.items()
            },
        }
    except ValueError as exc:
        detail = exc.args[0] if exc.args and isinstance(exc.args[0], dict) else str(exc)
        raise HTTPException(status_code=422, detail=detail) from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
