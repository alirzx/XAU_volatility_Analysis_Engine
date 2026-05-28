import time
from collections import defaultdict, deque

from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from src.api.config import settings


class InMemoryRateLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app):
        super().__init__(app)
        self._requests = defaultdict(deque)

    async def dispatch(self, request: Request, call_next):
        if request.url.path.startswith(("/health", "/docs", "/redoc", "/openapi.json")):
            return await call_next(request)

        identifier = request.headers.get("X-API-Key")
        if not identifier:
            identifier = request.client.host if request.client else "anonymous"

        now = time.time()
        bucket = self._requests[identifier]
        window = settings.rate_limit_window_seconds

        while bucket and now - bucket[0] > window:
            bucket.popleft()

        if len(bucket) >= settings.rate_limit_per_minute:
            return JSONResponse(
                status_code=429,
                content={
                    "detail": "Rate limit exceeded",
                    "limit": settings.rate_limit_per_minute,
                    "window_seconds": window,
                },
                headers={"Retry-After": str(window)},
            )

        bucket.append(now)
        return await call_next(request)
