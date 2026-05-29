from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.config import settings
from src.api.middleware.auth import ApiKeyAuthMiddleware
from src.api.middleware.rate_limit import InMemoryRateLimitMiddleware
from src.api.middleware.request_id import RequestIdMiddleware
from src.api.routers.admin import router as admin_router
from src.api.routers.health import router as health_router
from src.api.routers.models import router as models_router
from src.api.routers.predictions import router as predictions_router
from src.api.routers.registry import router as registry_router
from src.model_registry.registry import get_production_registry
from src.utils.logger import get_logger


logger = get_logger()


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        version=settings.version,
        description=(
            "REST API for XAUUSD relative realized-volatility forecasting. "
            "Default production model: bidirectional multi-branch LSTM."
        ),
    )

    app.add_middleware(ApiKeyAuthMiddleware)
    app.add_middleware(InMemoryRateLimitMiddleware)
    app.add_middleware(RequestIdMiddleware)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health_router)
    app.include_router(registry_router)
    app.include_router(models_router)
    app.include_router(predictions_router)
    app.include_router(admin_router)

    @app.on_event("startup")
    def startup_event():
        champion = get_production_registry().champion_name()
        logger.info(
            f"Starting {settings.app_name} v{settings.version} | "
            f"registry_champion={champion}"
        )

    return app


app = create_app()
