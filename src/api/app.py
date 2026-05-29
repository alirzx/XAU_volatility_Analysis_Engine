from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi

from src.api.config import settings
from src.api.middleware.auth import ApiKeyAuthMiddleware
from src.api.middleware.rate_limit import InMemoryRateLimitMiddleware
from src.api.middleware.request_id import RequestIdMiddleware
from src.api.routers.admin import router as admin_router
from src.api.routers.forecast import router as forecast_router
from src.api.routers.health import router as health_router
from src.api.routers.help import router as help_router
from src.api.routers.market import router as market_router
from src.api.routers.models import router as models_router
from src.api.routers.monitoring import router as monitoring_router
from src.api.routers.predictions import router as predictions_router
from src.api.routers.registry import router as registry_router
from src.model_registry.registry import get_production_registry
from src.utils.logger import get_logger


logger = get_logger()


PUBLIC_OPENAPI_PREFIXES = ("/health", "/help")


def install_openapi_security(app: FastAPI) -> None:
    def custom_openapi():
        if app.openapi_schema:
            return app.openapi_schema

        schema = get_openapi(
            title=app.title,
            version=app.version,
            description=app.description,
            routes=app.routes,
        )
        components = schema.setdefault("components", {})
        security_schemes = components.setdefault("securitySchemes", {})
        security_schemes["XApiKeyAuth"] = {
            "type": "apiKey",
            "in": "header",
            "name": "X-API-Key",
            "description": (
                "Required when XAU_API_KEY is configured. The Streamlit app "
                "uses XAU_WEBAPP_API_KEY to send this header."
            ),
        }

        for path, methods in schema.get("paths", {}).items():
            if path.startswith(PUBLIC_OPENAPI_PREFIXES):
                continue
            for operation in methods.values():
                if isinstance(operation, dict):
                    operation.setdefault("security", [{"XApiKeyAuth": []}])

        app.openapi_schema = schema
        return app.openapi_schema

    app.openapi = custom_openapi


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
    app.include_router(help_router)
    app.include_router(registry_router)
    app.include_router(models_router)
    app.include_router(market_router)
    app.include_router(predictions_router)
    app.include_router(forecast_router)
    app.include_router(monitoring_router)
    app.include_router(admin_router)
    install_openapi_security(app)

    @app.on_event("startup")
    def startup_event():
        champion = get_production_registry().champion_name()
        logger.info(
            f"Starting {settings.app_name} v{settings.version} | "
            f"registry_champion={champion}"
        )

    return app


app = create_app()
