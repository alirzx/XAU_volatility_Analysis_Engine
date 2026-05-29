from dataclasses import dataclass
from typing import Optional

from src.streaming.stream_state import get_live_stream_state


@dataclass
class RefreshJobResult:
    symbol: str
    model_name: Optional[str]
    source: Optional[str]
    status: str
    details: dict


def refresh_once(
    symbol: str,
    model_name: Optional[str] = None,
    source: Optional[str] = None,
) -> RefreshJobResult:
    state = get_live_stream_state()
    details = state.refresh(symbol=symbol, model_name=model_name, source=source)
    failures = [
        value for value in details["timeframes"].values() if value["status"] != "ready"
    ]
    return RefreshJobResult(
        symbol=symbol,
        model_name=model_name,
        source=source,
        status="rejected" if failures else "ready",
        details=details,
    )
