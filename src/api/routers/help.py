from typing import Any, Dict, List

from fastapi import APIRouter


router = APIRouter(prefix="/help", tags=["help"])


def _endpoint(
    method: str,
    path: str,
    purpose: str,
    input_contract: str,
    output_contract: str,
    auth_required: bool = True,
    notes: str | None = None,
) -> Dict[str, Any]:
    return {
        "method": method,
        "path": path,
        "purpose": purpose,
        "auth_required": auth_required,
        "input": input_contract,
        "output": output_contract,
        "notes": notes,
    }


ENDPOINT_GROUPS: List[Dict[str, Any]] = [
    {
        "category": "Help",
        "description": "Human and dashboard-readable API usage guide.",
        "endpoints": [
            _endpoint(
                "GET",
                "/help/endpoints",
                "Return endpoint explanations, authentication rules, and input/output summaries.",
                "No body.",
                "Grouped endpoint guide used by the Streamlit API Guide tab.",
                auth_required=False,
            ),
        ],
    },
    {
        "category": "Health",
        "description": "Runtime readiness and operational visibility.",
        "endpoints": [
            _endpoint(
                "GET",
                "/health",
                "Lightweight service status check.",
                "No body.",
                "Status, API version, and registry default model.",
                auth_required=False,
            ),
            _endpoint(
                "GET",
                "/health/deep",
                "Deep readiness check for artifacts, sequence data, loaded models, and latency metrics.",
                "No body.",
                "Readiness status, path checks, model availability, and route latency summary.",
                auth_required=False,
            ),
        ],
    },
    {
        "category": "Registry",
        "description": "Formal production model contract and promotion state.",
        "endpoints": [
            _endpoint(
                "GET",
                "/registry",
                "Return the full production registry document.",
                "No body.",
                "Champion, candidate, archived models, bundle paths, target/horizon contract, feature counts.",
            ),
            _endpoint(
                "GET",
                "/registry/champion",
                "Return only the active champion model contract.",
                "No body.",
                "Champion name, candidate, promotion reason, and champion model metadata.",
            ),
            _endpoint(
                "POST",
                "/admin/registry/promote",
                "Promote a registered model to champion and clear model-loader cache.",
                '{"model_name": "bidirectional_multibranch_lstm", "reason": "validated on test set"}',
                "Mutation status, new champion, previous champion, timestamp, promotion reason.",
            ),
            _endpoint(
                "POST",
                "/admin/registry/rollback",
                "Roll back champion to the previous champion recorded in the registry.",
                '{"reason": "rollback after production validation issue"}',
                "Mutation status, restored champion, previous champion, timestamp, rollback reason.",
            ),
        ],
    },
    {
        "category": "Models",
        "description": "Bundle discovery, contract inspection, warmup, and reload.",
        "endpoints": [
            _endpoint(
                "GET",
                "/models",
                "List available model bundles known to the API.",
                "No body.",
                "Model summaries with type, registry status, metrics, version, and hash.",
            ),
            _endpoint(
                "GET",
                "/models/{model_name}",
                "Inspect one deployed model bundle contract.",
                "Path parameter: model_name.",
                "Model metadata, target spec, feature columns, metrics, model version, model hash.",
            ),
            _endpoint(
                "POST",
                "/models/{model_name}/warmup",
                "Load model artifacts and run service initialization.",
                "Path parameter: model_name. Empty JSON body is accepted.",
                "Warmup status, model version, and model hash.",
            ),
            _endpoint(
                "POST",
                "/models/{model_name}/reload",
                "Clear cached model service and reload artifacts from disk.",
                "Path parameter: model_name. Empty JSON body is accepted.",
                "Reload status, model version, and model hash.",
            ),
        ],
    },
    {
        "category": "Prediction",
        "description": "Inference endpoints for feature tensors, stored sequences, batches, and raw candles.",
        "endpoints": [
            _endpoint(
                "POST",
                "/predict",
                "Run inference from a fully built feature window.",
                "JSON with model_name, x_5m, and optionally x_15m/x_1h for multi-branch models.",
                "Raw log-relative prediction, transformed ratio/percent change, regime, target contract, input shapes.",
                notes="Use this when another service already built the exact training-compatible feature tensor.",
            ),
            _endpoint(
                "POST",
                "/predict/batch",
                "Run multiple feature-window predictions in one request.",
                "JSON with model_name and samples list of /predict-style payloads.",
                "List of prediction responses.",
            ),
            _endpoint(
                "POST",
                "/predict/sequence-index",
                "Run inference against stored historical sequence arrays.",
                '{"model_name": "bidirectional_multibranch_lstm", "index": 102196}',
                "Prediction response plus actual target and transformed actual target.",
                notes="Index is a row in data/sequences/*.npy, useful for diagnostics rather than live trading.",
            ),
            _endpoint(
                "GET",
                "/predict/from-candles/example",
                "Generate a valid raw-candle smoke-test payload for a selected model.",
                "Optional query parameter: model_name.",
                "Payload example and minimum candle counts per timeframe.",
            ),
            _endpoint(
                "POST",
                "/predict/from-candles",
                "Build live features from raw OHLCV candles and run inference.",
                "JSON with model_name, candles_5m, and candles_15m/candles_1h for multi-branch models.",
                "Prediction response with timestamp from the latest valid feature window.",
                notes="Timestamps must be real ISO datetimes. Swagger placeholder values like \"string\" are invalid.",
            ),
        ],
    },
    {
        "category": "Market Buffer",
        "description": "Rolling live candle state and data-quality gates.",
        "endpoints": [
            _endpoint(
                "GET",
                "/market/provider/status",
                "Check whether the configured market-data provider can return a latest candle.",
                "Optional query parameters: source, symbol, timeframe.",
                "Provider readiness status, latest candle when available, or degradation reason.",
            ),
            _endpoint(
                "GET",
                "/market/buffer/status",
                "Inspect buffered candle counts, latest timestamps, freshness, and quality state.",
                "Optional query parameters: symbol, model_name.",
                "Per-symbol/per-timeframe buffer status.",
            ),
            _endpoint(
                "POST",
                "/market/buffer/refresh",
                "Fetch provider candles and update the rolling multi-timeframe buffer.",
                '{"symbol": "XAUUSD", "model_name": "champion", "source": "mt5"}',
                "Required candle counts and per-timeframe validation status.",
            ),
            _endpoint(
                "GET",
                "/market/buffer/latest",
                "Return the latest model-ready raw candle windows from the buffer.",
                "Query parameters: symbol, model_name.",
                "Buffered raw candles per required timeframe, after freshness and quality validation.",
                notes="Returns 422 when candles are stale, missing, invalid, or insufficient.",
            ),
        ],
    },
    {
        "category": "Live Forecast",
        "description": "Production flow that fetches or reads live candles, builds features, and predicts.",
        "endpoints": [
            _endpoint(
                "POST",
                "/forecast/live",
                "Run live forecast without requiring the client to build features or candle windows.",
                '{"symbol": "XAUUSD", "model_name": "champion", "source": "mt5"}',
                "Forecast response with prediction transform, data status, target contract, model version/hash.",
                notes="No live forecast runs unless all required timeframes pass quality and freshness checks.",
            ),
            _endpoint(
                "GET",
                "/forecast/stream",
                "Emit server-sent live forecast events for real-time clients.",
                "Query parameters: symbol, model_name, source, refresh_buffer, interval_seconds, iterations.",
                "text/event-stream events named forecast or error.",
                notes="Use iterations=0 for an open stream; every forecast event is persisted like /forecast/live.",
            ),
        ],
    },
    {
        "category": "Monitoring",
        "description": "Queryable live prediction history, delayed labels, and drift/performance summaries.",
        "endpoints": [
            _endpoint(
                "GET",
                "/monitoring/live",
                "Return recent live predictions and distribution summaries from SQLite.",
                "Optional query parameter: limit.",
                "Prediction counts, label status, prediction distributions, regime frequency, recent rows.",
            ),
            _endpoint(
                "GET",
                "/monitoring/drift",
                "Return basic feature, prediction, and residual drift report.",
                "Optional query parameter: limit.",
                "Drift status, warnings, prediction distribution, residual metrics, feature reference status.",
            ),
            _endpoint(
                "GET",
                "/monitoring/performance",
                "Return post-deployment performance for labeled predictions.",
                "Optional query parameter: limit.",
                "MAE, RMSE, bias, direction accuracy, recent labeled rows.",
            ),
            _endpoint(
                "GET",
                "/monitoring/label-status",
                "Return label coverage for persisted forecasts.",
                "No body.",
                "Total, labeled, unlabeled, and coverage ratio.",
            ),
            _endpoint(
                "POST",
                "/admin/labels/run",
                "Run delayed label rebuilding for matured predictions.",
                '{"limit": 100, "source": "csv_replay"}',
                "Job status, due rows, labeled rows, and row-level errors.",
            ),
        ],
    },
]


@router.get("/endpoints")
def endpoint_help():
    return {
        "authentication": {
            "header": "X-API-Key",
            "enabled_when": "XAU_API_KEY is set on the API process",
            "webapp_value": "XAU_WEBAPP_API_KEY should equal XAU_API_KEY when auth is enabled",
            "swagger": "Use the Authorize button in /docs, then paste the same key value.",
            "disabled_local_mode": "Leave XAU_API_KEY and XAU_WEBAPP_API_KEY empty to disable local auth.",
        },
        "groups": ENDPOINT_GROUPS,
    }
