import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import requests
import streamlit as st

from src.utils.env import load_dotenv
from src.webapp.api_client import VolatilityAPIClient


load_dotenv()

st.set_page_config(
    page_title="XAU Volatility Forecasting",
    page_icon="",
    layout="wide",
)


def inject_style():
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            max-width: 1500px;
        }
        [data-testid="stMetric"] {
            border: 1px solid rgba(127, 127, 127, 0.22);
            border-radius: 8px;
            padding: 0.75rem 0.85rem;
            background: rgba(127, 127, 127, 0.045);
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid rgba(127, 127, 127, 0.18);
            border-radius: 8px;
        }
        .small-muted {
            color: rgba(127, 127, 127, 0.9);
            font-size: 0.86rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric_value(metrics, key):
    if not metrics:
        return None
    value = metrics.get(key)
    return f"{value:.4f}" if isinstance(value, (int, float)) else value


def load_json_upload(uploaded_file):
    if uploaded_file is None:
        return None
    return json.loads(uploaded_file.getvalue().decode("utf-8"))


def safe_api_call(label, fn):
    try:
        return fn()
    except requests.HTTPError as exc:
        detail = exc.response.text if exc.response is not None else str(exc)
        if exc.response is not None and exc.response.status_code == 401:
            st.error(
                f"{label} failed: unauthorized. Set XAU_WEBAPP_API_KEY to the "
                "same value as the API process XAU_API_KEY, or leave both empty "
                "for local unauthenticated mode."
            )
        else:
            st.error(f"{label} failed: {detail}")
    except Exception as exc:
        st.error(f"{label} failed: {exc}")
    return None


def models_dataframe(models):
    rows = []
    for model in models:
        metrics = model.get("metrics") or {}
        rows.append(
            {
                "model": model["name"],
                "type": model["model_type"],
                "default": model.get("is_default", False),
                "rmse": metrics.get("rmse"),
                "mae": metrics.get("mae"),
                "r2": metrics.get("r2"),
                "corr": metrics.get("correlation"),
                "spearman": metrics.get("spearman_correlation"),
                "direction_acc": metrics.get("volatility_direction_accuracy"),
                "bias": metrics.get("bias"),
                "hash": (model.get("model_hash") or "")[:12],
            }
        )
    return pd.DataFrame(rows)


def render_model_cards(models):
    if not models:
        st.info("No model bundles are visible to the API.")
        return

    cols = st.columns(min(len(models), 4))
    for i, model in enumerate(models):
        metrics = model.get("metrics") or {}
        with cols[i % len(cols)]:
            name = model["name"]
            if model.get("is_default"):
                name = f"{name} *"
            st.markdown(f"#### {name}")
            st.caption(model["model_type"])
            st.metric("RMSE", metric_value(metrics, "rmse") or "n/a")
            st.metric("MAE", metric_value(metrics, "mae") or "n/a")
            st.metric(
                "Direction",
                metric_value(metrics, "volatility_direction_accuracy") or "n/a",
            )


def render_metrics_chart(models):
    df = models_dataframe(models)
    if df.empty:
        return

    st.dataframe(df, use_container_width=True, hide_index=True)

    chart_df = df.set_index("model")
    left, right = st.columns(2)
    with left:
        st.markdown("#### Error Metrics")
        st.bar_chart(chart_df[["mae", "rmse"]])
    with right:
        st.markdown("#### Skill Metrics")
        st.bar_chart(chart_df[["r2", "corr", "spearman", "direction_acc"]])


def render_health_panel(health, deep_health):
    cols = st.columns(4)
    cols[0].metric("API Status", health.get("status", "unknown"))
    cols[1].metric("Version", health.get("version", "n/a"))
    cols[2].metric("Default Model", health.get("default_model", "n/a"))
    cols[3].metric(
        "Deep Health",
        deep_health.get("status", "n/a") if deep_health else "n/a",
    )

    if deep_health:
        latency = deep_health.get("latency", {}).get("routes", {})
        if latency:
            rows = []
            for route, stats in latency.items():
                row = {"route": route}
                row.update(stats)
                rows.append(row)
            st.markdown("#### API Latency")
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_prediction_response(response):
    pred = response["prediction"]
    actual = response.get("actual_target")
    pred_t = response.get("prediction_transformed", {})
    actual_t = response.get("actual_target_transformed") or {}
    regime = response["volatility_regime"]

    st.session_state.setdefault("prediction_history", [])
    st.session_state["prediction_history"].append(
        {
            "model": response.get("model_name"),
            "request_id": response.get("request_id"),
            "timestamp": response.get("timestamp"),
            "sequence_index": response.get("sequence_index"),
            "raw_prediction": pred,
            "raw_actual": actual,
            "raw_error": pred - actual if actual is not None else None,
            "prediction_pct": pred_t.get("volatility_change_pct"),
            "actual_pct": actual_t.get("volatility_change_pct"),
            "regime": regime,
        }
    )

    cols = st.columns(5)
    cols[0].metric("Raw Prediction", f"{pred:.6f}")
    cols[1].metric("Regime", regime)
    cols[2].metric("Pred Ratio", f"{pred_t.get('volatility_ratio', 0.0):.4f}x")
    cols[3].metric(
        "Pred Vol Change",
        f"{pred_t.get('volatility_change_pct', 0.0):+.2f}%",
    )
    cols[4].metric("Request ID", (response.get("request_id") or "n/a")[:8])

    if actual is not None:
        actual_cols = st.columns(4)
        actual_cols[0].metric("Raw Target", f"{actual:.6f}")
        actual_cols[1].metric("Raw Error", f"{pred - actual:+.6f}")
        actual_cols[2].metric(
            "Target Ratio",
            f"{actual_t.get('volatility_ratio', 0.0):.4f}x",
        )
        actual_cols[3].metric(
            "Target Vol Change",
            f"{actual_t.get('volatility_change_pct', 0.0):+.2f}%",
        )

    raw_rows = [{"name": "prediction", "raw": pred}]
    if actual is not None:
        raw_rows.append({"name": "actual", "raw": actual})

    transformed_rows = [
        {
            "name": "prediction",
            "ratio": pred_t.get("volatility_ratio"),
            "change_pct": pred_t.get("volatility_change_pct"),
        }
    ]
    if actual_t:
        transformed_rows.append(
            {
                "name": "actual",
                "ratio": actual_t.get("volatility_ratio"),
                "change_pct": actual_t.get("volatility_change_pct"),
            }
        )

    left, right = st.columns(2)
    with left:
        st.markdown("#### Raw Target Space")
        st.bar_chart(pd.DataFrame(raw_rows).set_index("name"))
    with right:
        st.markdown("#### Market Interpretation")
        st.bar_chart(pd.DataFrame(transformed_rows).set_index("name"))

    history = pd.DataFrame(st.session_state["prediction_history"])
    if not history.empty:
        st.markdown("#### Session Prediction History")
        st.dataframe(history.tail(20), use_container_width=True, hide_index=True)
        render_prediction_history_charts(history)

    with st.expander("Full API Response"):
        st.json(response)


def render_prediction_history_charts(history: pd.DataFrame):
    indexed = history.reset_index(names="sample")

    raw_cols = ["raw_prediction"]
    if indexed["raw_actual"].notna().any():
        raw_cols.append("raw_actual")

    raw_chart = indexed[["sample", *raw_cols]].copy()
    raw_chart["zero"] = 0.0
    raw_chart = raw_chart.set_index("sample")

    pct_cols = ["prediction_pct"]
    if indexed["actual_pct"].notna().any():
        pct_cols.append("actual_pct")

    pct_chart = indexed[["sample", *pct_cols]].copy()
    pct_chart["zero"] = 0.0
    pct_chart = pct_chart.set_index("sample")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Raw Prediction History")
        st.line_chart(raw_chart)
    with right:
        st.markdown("#### Percent Change History")
        st.line_chart(pct_chart)


def render_sequence_range_diagnostic(client, selected_model):
    with st.expander("Sequence Range Diagnostic"):
        cols = st.columns(3)
        start = cols[0].number_input("Start index", min_value=0, value=102196, step=1)
        count = cols[1].number_input("Samples", min_value=1, max_value=50, value=12, step=1)
        step = cols[2].number_input("Step", min_value=1, max_value=100, value=1, step=1)

        if st.button("Run Sequence Diagnostic"):
            rows = []
            for idx in range(int(start), int(start) + int(count) * int(step), int(step)):
                response = safe_api_call(
                    f"Sequence diagnostic {idx}",
                    lambda idx=idx: client.predict_sequence_index(
                        index=idx,
                        model_name=selected_model,
                    ),
                )
                if not response:
                    continue

                pred_t = response.get("prediction_transformed", {})
                actual_t = response.get("actual_target_transformed") or {}
                actual = response.get("actual_target")
                prediction = response["prediction"]
                rows.append(
                    {
                        "sequence_index": idx,
                        "timestamp": response.get("timestamp"),
                        "raw_prediction": prediction,
                        "raw_actual": actual,
                        "raw_error": prediction - actual if actual is not None else None,
                        "prediction_pct": pred_t.get("volatility_change_pct"),
                        "actual_pct": actual_t.get("volatility_change_pct"),
                        "prediction_regime": response.get("volatility_regime"),
                        "actual_regime": actual_t.get("volatility_regime"),
                    }
                )

            if not rows:
                return

            df = pd.DataFrame(rows).set_index("sequence_index")
            st.dataframe(df, use_container_width=True)

            raw_cols = ["raw_prediction"]
            if df["raw_actual"].notna().any():
                raw_cols.append("raw_actual")
            raw_chart = df[raw_cols].copy()
            raw_chart["zero"] = 0.0

            pct_cols = ["prediction_pct"]
            if df["actual_pct"].notna().any():
                pct_cols.append("actual_pct")
            pct_chart = df[pct_cols].copy()
            pct_chart["zero"] = 0.0

            left, right = st.columns(2)
            with left:
                st.markdown("#### Raw Predictions vs Actual")
                st.line_chart(raw_chart)
            with right:
                st.markdown("#### Percent Change Predictions vs Actual")
                st.line_chart(pct_chart)


def render_sequence_mode(client, selected_model):
    index = st.number_input("Sequence index", min_value=0, value=0, step=1)
    st.caption(
        "This calls /predict/sequence-index. Indexes are rows in data/sequences; "
        "they are historical stored examples, not live market data."
    )

    if st.button("Predict Stored Sequence", type="primary"):
        response = safe_api_call(
            "Sequence prediction",
            lambda: client.predict_sequence_index(
                index=int(index),
                model_name=selected_model,
            ),
        )
        if response:
            render_prediction_response(response)

    render_sequence_range_diagnostic(client, selected_model)


def render_feature_json_mode(client, selected_model):
    uploaded = st.file_uploader("Prediction JSON", type=["json"])
    payload = load_json_upload(uploaded)

    if payload is not None:
        payload["model_name"] = payload.get("model_name") or selected_model
        st.json(payload)

    if st.button("Submit Feature Window", type="primary", disabled=payload is None):
        response = safe_api_call("Feature-window prediction", lambda: client.predict(payload))
        if response:
            render_prediction_response(response)


def render_raw_candle_mode(client, selected_model):
    left, right = st.columns([1, 1])
    with left:
        if st.button("Load API Example Payload"):
            example = safe_api_call(
                "Load candle example",
                lambda: client.candle_example(selected_model),
            )
            if example:
                st.session_state["candle_payload_text"] = json.dumps(
                    example["payload"],
                    indent=2,
                )
                st.session_state["minimum_raw_candles"] = example.get(
                    "minimum_raw_candles",
                    {},
                )

    with right:
        minimums = st.session_state.get("minimum_raw_candles")
        if minimums:
            st.metric("Minimum 5m Candles", minimums.get("x_5m"))
            if minimums.get("x_15m"):
                st.caption(
                    f"15m: {minimums['x_15m']} | 1h: {minimums['x_1h']}"
                )

    default_payload = st.session_state.get(
        "candle_payload_text",
        json.dumps(
            {
                "model_name": selected_model,
                "candles_5m": [],
                "candles_15m": None,
                "candles_1h": None,
            },
            indent=2,
        ),
    )

    payload_text = st.text_area(
        "Raw candle request JSON",
        value=default_payload,
        height=360,
    )
    st.session_state["candle_payload_text"] = payload_text

    payload = None
    try:
        payload = json.loads(payload_text)
        payload["model_name"] = payload.get("model_name") or selected_model
    except json.JSONDecodeError as exc:
        st.error(f"Invalid JSON: {exc}")

    if st.button("Submit Raw Candles", type="primary", disabled=payload is None):
        response = safe_api_call(
            "Raw-candle prediction",
            lambda: client.predict_from_candles(payload),
        )
        if response:
            render_prediction_response(response)


def render_live_forecast_response(response):
    prediction = response.get("prediction", {})
    data_status = response.get("data_status", {})

    cols = st.columns(5)
    cols[0].metric("Symbol", response.get("symbol", "n/a"))
    cols[1].metric("Model", response.get("model_name", "n/a"))
    cols[2].metric("Status", response.get("model_status", "n/a"))
    cols[3].metric("Raw", f"{prediction.get('raw', 0.0):.6f}")
    cols[4].metric("Regime", prediction.get("regime", "n/a"))

    pct_cols = st.columns(3)
    pct_cols[0].metric(
        "Vol Ratio",
        f"{prediction.get('volatility_ratio', 0.0):.4f}x",
    )
    pct_cols[1].metric(
        "Vol Change",
        f"{prediction.get('volatility_change_pct', 0.0):+.2f}%",
    )
    pct_cols[2].metric("Fresh Data", str(data_status.get("fresh", False)))

    rows = []
    for timeframe, status in (data_status.get("timeframes") or {}).items():
        rows.append(
            {
                "timeframe": timeframe,
                "candles": status.get("candles"),
                "required": status.get("required"),
                "latest": status.get("latest"),
                "fresh": status.get("fresh"),
                "status": status.get("status"),
                "reason": status.get("reason"),
            }
        )
    if rows:
        st.markdown("#### Data Status")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with st.expander("Full Live Forecast Response"):
        st.json(response)


def render_live_forecast_panel(client, selected_model):
    st.markdown("#### Provider-Backed Live Forecast")
    cols = st.columns([1, 1, 1, 1])
    symbol = cols[0].text_input("Symbol", value=os.getenv("XAU_SYMBOL", "XAUUSD"))
    source = cols[1].text_input(
        "Source",
        value=os.getenv("XAU_MARKET_DATA_PROVIDER", "csv_replay"),
    )
    model_choice = cols[2].selectbox(
        "Live model",
        ["champion", selected_model],
        index=0,
    )
    refresh = cols[3].checkbox("Refresh first", value=True)

    stream_cols = st.columns([1, 1, 2])
    stream_interval = stream_cols[0].number_input(
        "Stream seconds",
        min_value=1,
        max_value=3600,
        value=60,
        step=1,
    )
    stream_iterations = stream_cols[1].number_input(
        "Stream events",
        min_value=0,
        max_value=10000,
        value=0,
        step=1,
        help="0 keeps the server-sent event stream open.",
    )
    stream_url = client.forecast_stream_url(
        symbol=symbol,
        model_name=model_choice,
        source=source,
        refresh_buffer=refresh,
        interval_seconds=float(stream_interval),
        iterations=int(stream_iterations),
    )
    stream_cols[2].text_input("SSE stream URL", value=stream_url)

    left, middle, right, extra = st.columns(4)
    with left:
        if st.button("Provider Status"):
            result = safe_api_call(
                "Load provider status",
                lambda: client.provider_status(source, symbol, "5m"),
            )
            if result:
                if result.get("status") == "ready":
                    st.success("Provider ready")
                else:
                    st.warning(result.get("reason", "Provider is not ready"))
                st.json(result)
    with middle:
        if st.button("Refresh Buffer"):
            result = safe_api_call(
                "Refresh candle buffer",
                lambda: client.refresh_buffer(symbol, model_choice, source),
            )
            if result:
                st.json(result)
    with right:
        if st.button("Buffer Status"):
            result = safe_api_call(
                "Load buffer status",
                lambda: client.buffer_status(symbol, model_choice),
            )
            if result:
                st.json(result)
    with extra:
        if st.button("Run Live Forecast", type="primary"):
            result = safe_api_call(
                "Live forecast",
                lambda: client.live_forecast(
                    symbol=symbol,
                    model_name=model_choice,
                    source=source,
                    refresh_buffer=refresh,
                ),
            )
            if result:
                render_live_forecast_response(result)


def render_model_operations(client, selected_model, models, health, deep_health):
    st.subheader("Operations")
    render_health_panel(health, deep_health)
    st.divider()

    cols = st.columns(3)
    with cols[0]:
        if st.button("Warm Up Model"):
            result = safe_api_call(
                "Model warmup",
                lambda: client.warmup_model(selected_model),
            )
            if result:
                st.success(f"{result['model_name']} is {result['status']}")
                st.json(result)
    with cols[1]:
        if st.button("Reload Model"):
            result = safe_api_call(
                "Model reload",
                lambda: client.reload_model(selected_model),
            )
            if result:
                st.success(f"{result['model_name']} {result['status']}")
                st.json(result)
    with cols[2]:
        if st.button("Refresh Page Data"):
            st.rerun()

    st.divider()
    st.subheader("Model Performance")
    render_model_cards(models)
    st.divider()
    render_metrics_chart(models)


def render_registry_panel(client, models):
    st.subheader("Production Registry")
    registry = safe_api_call("Load registry", client.registry)
    champion = safe_api_call("Load registry champion", client.registry_champion)

    if not registry:
        st.info("The API registry endpoint is not available.")
        return

    cols = st.columns(4)
    cols[0].metric("Champion", registry.get("champion", "n/a"))
    cols[1].metric("Candidate", registry.get("candidate") or "n/a")
    cols[2].metric("Archived", len(registry.get("archived") or []))
    cols[3].metric("Updated", str(registry.get("updated_at") or "n/a")[:19])

    st.caption(registry.get("promotion_reason", ""))

    model_rows = []
    for name, details in (registry.get("models") or {}).items():
        model_rows.append(
            {
                "model": name,
                "status": details.get("status"),
                "type": details.get("model_type"),
                "target": details.get("target"),
                "horizon_min": details.get("horizon_minutes"),
                "features": details.get("feature_count"),
                "hash": (details.get("model_hash") or "")[:12],
            }
        )
    if model_rows:
        st.dataframe(pd.DataFrame(model_rows), use_container_width=True, hide_index=True)

    if champion:
        with st.expander("Champion Contract"):
            st.json(champion)

    with st.expander("Registry Admin Controls"):
        st.warning(
            "Promotion changes the API default model for requests without model_name. "
            "Use it only after validation/test review."
        )
        model_names = [m["name"] for m in models]
        target_model = st.selectbox(
            "Promotion target",
            model_names,
            key="registry_promotion_target",
        )
        reason = st.text_input(
            "Promotion reason",
            value="Manual promotion from Streamlit operations dashboard",
        )
        left, right = st.columns(2)
        with left:
            if st.button("Promote Model"):
                result = safe_api_call(
                    "Promote registry model",
                    lambda: client.promote_model(target_model, reason),
                )
                if result:
                    st.success(f"Promoted champion: {result['champion']}")
                    st.json(result)
        with right:
            rollback_reason = st.text_input(
                "Rollback reason",
                value="Manual rollback from Streamlit operations dashboard",
            )
            if st.button("Rollback Champion"):
                result = safe_api_call(
                    "Rollback registry champion",
                    lambda: client.rollback_registry(rollback_reason),
                )
                if result:
                    st.success(f"Current champion: {result['champion']}")
                    st.json(result)


def render_endpoint_guide(client):
    guide = safe_api_call("Load endpoint guide", client.endpoint_help)
    if not guide:
        return

    auth = guide.get("authentication", {})
    st.subheader("Authentication")
    cols = st.columns(4)
    cols[0].metric("Header", auth.get("header", "X-API-Key"))
    cols[1].metric("API Env", "XAU_API_KEY")
    cols[2].metric("Web App Env", "XAU_WEBAPP_API_KEY")
    cols[3].metric("Local Disable", "both empty")
    st.caption(auth.get("swagger", ""))

    for group in guide.get("groups", []):
        st.subheader(group.get("category", "Endpoints"))
        st.caption(group.get("description", ""))
        rows = []
        for endpoint in group.get("endpoints", []):
            rows.append(
                {
                    "method": endpoint.get("method"),
                    "path": endpoint.get("path"),
                    "auth": endpoint.get("auth_required"),
                    "purpose": endpoint.get("purpose"),
                    "input": endpoint.get("input"),
                    "output": endpoint.get("output"),
                    "notes": endpoint.get("notes"),
                }
            )
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_monitoring(client):
    cols = st.columns([1, 1, 1])
    limit = cols[0].number_input("Rows", min_value=10, max_value=5000, value=500, step=10)
    label_limit = cols[1].number_input(
        "Label job limit",
        min_value=1,
        max_value=5000,
        value=100,
        step=10,
    )
    source = cols[2].text_input(
        "Label provider",
        value=os.getenv("XAU_MARKET_DATA_PROVIDER", "csv_replay"),
    )

    if st.button("Run Delayed Label Job"):
        result = safe_api_call(
            "Run delayed label job",
            lambda: client.run_label_job(int(label_limit), source or None),
        )
        if result:
            st.json(result)

    live = safe_api_call("Load live monitoring", lambda: client.monitoring_live(int(limit)))
    drift = safe_api_call("Load drift monitoring", lambda: client.monitoring_drift(int(limit)))
    performance = safe_api_call(
        "Load performance monitoring",
        lambda: client.monitoring_performance(int(limit)),
    )

    if live:
        st.markdown("#### Live Prediction Store")
        label_status = live.get("label_status") or {}
        metric_cols = st.columns(4)
        metric_cols[0].metric("Rows", live.get("count", 0))
        metric_cols[1].metric("Labeled", label_status.get("labeled", 0))
        metric_cols[2].metric("Unlabeled", label_status.get("unlabeled", 0))
        metric_cols[3].metric(
            "Coverage",
            f"{label_status.get('label_coverage', 0.0) * 100:.1f}%",
        )

        pred = live.get("prediction") or {}
        pct = live.get("volatility_change_pct") or {}
        dist_rows = [
            {"metric": "raw_prediction", **pred},
            {"metric": "volatility_change_pct", **pct},
        ]
        st.dataframe(pd.DataFrame(dist_rows), use_container_width=True, hide_index=True)

        recent = live.get("recent") or []
        if recent:
            recent_df = pd.DataFrame(recent)
            st.markdown("#### Recent Forecast Rows")
            st.dataframe(recent_df, use_container_width=True, hide_index=True)
            chart_cols = [
                c for c in ["raw_prediction", "volatility_change_pct"] if c in recent_df
            ]
            if chart_cols:
                st.line_chart(recent_df[list(reversed(chart_cols))])

    if drift:
        st.markdown("#### Drift")
        st.metric("Drift Status", drift.get("status", "unknown"))
        warnings = drift.get("warnings") or []
        if warnings:
            st.warning(", ".join(warnings))
        with st.expander("Full Drift Report"):
            st.json(drift)

    if performance:
        st.markdown("#### Labeled Performance")
        perf_cols = st.columns(4)
        perf_cols[0].metric("Labeled Rows", performance.get("count", 0))
        perf_cols[1].metric("MAE", metric_value(performance, "mae") or "n/a")
        perf_cols[2].metric("RMSE", metric_value(performance, "rmse") or "n/a")
        perf_cols[3].metric("Bias", metric_value(performance, "bias") or "n/a")


def render_contract(client, selected_model):
    metadata = safe_api_call(
        "Load model metadata",
        lambda: client.model_metadata(selected_model),
    )
    if not metadata:
        return

    cols = st.columns(4)
    cols[0].metric("Model Type", metadata["model_type"])
    cols[1].metric("Features", len(metadata["feature_columns"]))
    cols[2].metric("Version", str(metadata.get("model_version") or "n/a")[:19])
    cols[3].metric("Hash", (metadata.get("model_hash") or "n/a")[:12])

    target = metadata.get("target_spec", {})
    seq = metadata["metadata"].get("sequence_config", {})
    st.markdown("#### Forecast Target")
    target_cols = st.columns(4)
    target_cols[0].metric("Target Column", target.get("column", "n/a"))
    target_cols[1].metric("Target Type", target.get("type", "n/a"))
    target_cols[2].metric("Horizon Bars", target.get("horizon_bars", "n/a"))
    target_cols[3].metric("Horizon Minutes", target.get("horizon_minutes", "n/a"))

    left, right = st.columns([1, 1])
    with left:
        st.markdown("#### Sequence Config")
        st.json(seq)
    with right:
        st.markdown("#### Target Spec")
        st.json(target)

    st.markdown("#### Feature Columns")
    features = pd.DataFrame(
        {
            "position": range(len(metadata["feature_columns"])),
            "feature": metadata["feature_columns"],
        }
    )
    st.dataframe(features, use_container_width=True, hide_index=True)


def render_reports():
    report_root = Path(
        os.getenv("XAU_REPORT_ROOT", "reports/pipeline_visualizations")
    )

    if not report_root.exists():
        st.info("No local visualization reports found.")
        return

    csvs = sorted(report_root.rglob("*.csv"))
    pngs = sorted(report_root.rglob("*.png"))

    left, right = st.columns([1, 2])
    with left:
        report_type = st.radio("Artifact type", ["Plots", "Tables"], horizontal=True)

    if report_type == "Plots":
        if not pngs:
            st.info("No plot artifacts found.")
            return
        selected = st.selectbox(
            "Plot",
            [str(p.relative_to(report_root)) for p in pngs],
        )
        if selected:
            st.image(str(report_root / selected), use_container_width=True)
    else:
        if not csvs:
            st.info("No table artifacts found.")
            return
        selected = st.selectbox(
            "Table",
            [str(p.relative_to(report_root)) for p in csvs],
        )
        if selected:
            df = pd.read_csv(report_root / selected)
            st.dataframe(df, use_container_width=True, hide_index=True)


def main():
    inject_style()
    st.title("XAU Volatility Forecasting")
    st.caption("Production API driven inference, monitoring, and model diagnostics")

    with st.sidebar:
        st.header("Connection")
        api_url = st.text_input(
            "Base URL",
            value=os.getenv("XAU_WEBAPP_API_BASE_URL", "http://127.0.0.1:8000"),
        )
        api_key = st.text_input(
            "API Key",
            value=os.getenv("XAU_WEBAPP_API_KEY", ""),
            type="password",
        )
        client = VolatilityAPIClient(api_url, api_key=api_key or None)

        health = safe_api_call("API health", client.health)
        if not health:
            st.stop()
        st.success(f"Connected: {health['status']}")

        deep_health = safe_api_call("Deep health", client.deep_health)
        champion = safe_api_call("Registry champion", client.registry_champion)
        models = safe_api_call("List models", client.list_models) or []
        model_names = [m["name"] for m in models]
        if not model_names:
            st.error("No models are available from the API.")
            st.stop()

        champion_name = (champion or {}).get("name")
        default_index = 0
        if champion_name in model_names:
            default_index = model_names.index(champion_name)
        else:
            default_index = next(
                (i for i, m in enumerate(models) if m.get("is_default")),
                0,
            )
        selected_model = st.selectbox(
            "Model",
            model_names,
            index=default_index,
        )

        selected = next((m for m in models if m["name"] == selected_model), {})
        st.caption(f"Type: {selected.get('model_type', 'n/a')}")
        if selected.get("model_hash"):
            st.caption(f"Hash: {selected['model_hash'][:12]}")

    tab_predict, tab_live, tab_ops, tab_monitoring, tab_contract, tab_guide, tab_reports = st.tabs(
        [
            "Inference",
            "Live Candles",
            "Models & Ops",
            "Monitoring",
            "Contract",
            "API Guide",
            "Reports",
        ]
    )

    with tab_predict:
        st.subheader("Prediction")
        mode = st.radio(
            "Input mode",
            ["Stored sequence index", "Feature-window JSON"],
            horizontal=True,
        )
        if mode == "Stored sequence index":
            render_sequence_mode(client, selected_model)
        else:
            render_feature_json_mode(client, selected_model)

    with tab_live:
        st.subheader("Live Candle Prediction")
        st.markdown(
            '<p class="small-muted">Use provider-backed live forecasts for the '
            "production path. The manual candle payload remains available for "
            "debugging and external feed integration tests.</p>",
            unsafe_allow_html=True,
        )
        render_live_forecast_panel(client, selected_model)
        st.divider()
        st.markdown("#### Manual Raw Candle Payload")
        render_raw_candle_mode(client, selected_model)

    with tab_ops:
        render_registry_panel(client, models)
        st.divider()
        render_model_operations(client, selected_model, models, health, deep_health)

    with tab_monitoring:
        st.subheader("Live Monitoring")
        render_monitoring(client)

    with tab_contract:
        st.subheader("Model Contract")
        render_contract(client, selected_model)

    with tab_guide:
        st.subheader("Endpoint Guide")
        render_endpoint_guide(client)

    with tab_reports:
        st.subheader("Local Report Artifacts")
        render_reports()


if __name__ == "__main__":
    main()
