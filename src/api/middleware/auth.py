from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from src.api.config import settings


PUBLIC_PATH_PREFIXES = (
    "/health",
    "/help",
    "/docs",
    "/redoc",
    "/openapi.json",
)


class ApiKeyAuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if not settings.api_key:
            return await call_next(request)

        if request.url.path.startswith(PUBLIC_PATH_PREFIXES):
            return await call_next(request)

        supplied_key = request.headers.get("X-API-Key")
        if supplied_key != settings.api_key:
            return JSONResponse(
                status_code=401,
                content={"detail": "Missing or invalid X-API-Key"},
            )

        return await call_next(request)
