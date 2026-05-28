import json
import time
import uuid
from contextvars import ContextVar
from threading import Lock

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from src.api.config import settings
from src.monitoring.latency import latency_monitor
from src.utils.logger import get_logger


logger = get_logger()
request_log_lock = Lock()
request_id_context: ContextVar[str | None] = ContextVar(
    "request_id",
    default=None,
)


def get_request_id() -> str | None:
    return request_id_context.get()


class RequestIdMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        token = request_id_context.set(request_id)
        start = time.perf_counter()

        try:
            response = await call_next(request)
            return response
        finally:
            latency_ms = (time.perf_counter() - start) * 1000.0
            latency_monitor.record(
                path=request.url.path,
                method=request.method,
                latency_ms=latency_ms,
            )
            request_id_context.reset(token)

            if "response" in locals():
                response.headers["X-Request-ID"] = request_id
                response.headers["X-Process-Time-Ms"] = f"{latency_ms:.3f}"

            event = {
                "event": "api_request",
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "latency_ms": round(latency_ms, 3),
                "client": request.client.host if request.client else None,
            }
            logger.info(event)
            settings.api_request_log_path.parent.mkdir(parents=True, exist_ok=True)
            with request_log_lock:
                with open(settings.api_request_log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(event, separators=(",", ":")) + "\n")
