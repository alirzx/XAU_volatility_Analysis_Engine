import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from src.webapp.api_client import VolatilityAPIClient


st.set_page_config(
    page_title="XAU Volatility Forecasting",
    page_icon="",
    layout="wide",
)


def metric_value(metrics, key):
    if not metrics:
        return None
    value = metrics.get(key)
    return f"{value:.4f}" if isinstance(value, (int, float)) else value


def render_model_cards(models):
    cols = st.columns(min(len(models), 4) or 1)

    for i, model in enumerate(models):
        metrics = model.get("metrics") or {}
        with cols[i % len(cols)]:
            st.markdown(f"### {model['name']}")
            st.caption(model["model_type"])
            st.metric("RMSE", metric_value(metrics, "rmse") or "n/a")
            st.metric("MAE", metric_value(metrics, "mae") or "n/a")
            st.metric(
                "Vol Direction",
                metric_value(metrics, "volatility_direction_accuracy") or "n/a",
            )


def render_metrics_chart(models):
    rows = []
    for model in models:
        metrics = model.get("metrics") or {}
        if metrics:
            rows.append(
                {
                    "model": model["name"],
                    "mae": metrics.get("mae"),
                    "rmse": metrics.get("rmse"),
                    "r2": metrics.get("r2"),
                    "correlation": metrics.get("correlation"),
                    "spearman": metrics.get("spearman_correlation"),
                    "direction_accuracy": metrics.get(
                        "volatility_direction_accuracy"
                    ),
                    "bias": metrics.get("bias"),
                }
            )

    if not rows:
        st.info("No evaluation metrics available from the API.")
        return

    df = pd.DataFrame(rows).set_index("model")
    st.dataframe(df, use_container_width=True)
    st.bar_chart(df[["mae", "rmse"]])
    st.bar_chart(df[["r2", "correlation", "spearman", "direction_accuracy"]])


def render_prediction_response(response):
    pred = response["prediction"]
    actual = response.get("actual_target")
    pred_t = response.get("prediction_transformed", {})
    actual_t = response.get("actual_target_transformed") or {}
    regime = response["volatility_regime"]

    cols = st.columns(4)
    cols[0].metric("Raw Prediction", f"{pred:.6f}")
    cols[1].metric("Regime", regime)
    cols[2].metric("Raw Target", f"{actual:.6f}" if actual is not None else "n/a")

    if actual is not None:
        cols[3].metric("Raw Error", f"{pred - actual:+.6f}")
    else:
        cols[3].metric("Raw Error", "n/a")

    st.markdown("#### Transformed Interpretation")
    transformed_cols = st.columns(4)
    transformed_cols[0].metric(
        "Pred Ratio",
        f"{pred_t.get('volatility_ratio', 0.0):.4f}x",
    )
    transformed_cols[1].metric(
        "Pred Vol Change",
        f"{pred_t.get('volatility_change_pct', 0.0):+.2f}%",
    )

    if actual_t:
        transformed_cols[2].metric(
            "Target Ratio",
            f"{actual_t.get('volatility_ratio', 0.0):.4f}x",
        )
        transformed_cols[3].metric(
            "Target Vol Change",
            f"{actual_t.get('volatility_change_pct', 0.0):+.2f}%",
        )
    else:
        transformed_cols[2].metric("Target Ratio", "n/a")
        transformed_cols[3].metric("Target Vol Change", "n/a")

    chart_rows = [{"name": "prediction", "value": pred}]
    if actual is not None:
        chart_rows.append({"name": "actual", "value": actual})
    chart_df = pd.DataFrame(chart_rows).set_index("name")
    st.bar_chart(chart_df)

    transformed_chart_rows = [
        {
            "name": "prediction",
            "volatility_ratio": pred_t.get("volatility_ratio"),
            "volatility_change_pct": pred_t.get("volatility_change_pct"),
        }
    ]

    if actual_t:
        transformed_chart_rows.append(
            {
                "name": "actual",
                "volatility_ratio": actual_t.get("volatility_ratio"),
                "volatility_change_pct": actual_t.get("volatility_change_pct"),
            }
        )

    transformed_df = pd.DataFrame(transformed_chart_rows).set_index("name")
    st.bar_chart(transformed_df)

    with st.expander("Full API Response"):
        st.json(response)


def load_json_upload(uploaded_file):
    if uploaded_file is None:
        return None
    return json.loads(uploaded_file.getvalue().decode("utf-8"))


def main():
    st.title("XAU Volatility Forecasting")
    st.caption("REST API driven inference dashboard")

    with st.sidebar:
        st.header("API")
        api_url = st.text_input("Base URL", value="http://127.0.0.1:8000")
        client = VolatilityAPIClient(api_url)

        try:
            health = client.health()
            st.success(f"Connected: {health['status']}")
        except Exception as exc:
            st.error(f"API unavailable: {exc}")
            st.stop()

        models = client.list_models()
        model_names = [m["name"] for m in models]
        default_index = next(
            (i for i, m in enumerate(models) if m.get("is_default")),
            0,
        )
        selected_model = st.selectbox(
            "Model",
            model_names,
            index=default_index,
        )

    tab_predict, tab_models, tab_contract, tab_reports = st.tabs(
        ["Inference", "Model Performance", "Contract", "Reports"]
    )

    with tab_predict:
        st.subheader("Prediction")
        mode = st.radio(
            "Input mode",
            ["Stored sequence index", "Feature-window JSON", "Raw-candle JSON"],
            horizontal=True,
        )

        if mode == "Stored sequence index":
            index = st.number_input(
                "Sequence index",
                min_value=0,
                value=0,
                step=1,
            )

            if st.button("Predict", type="primary"):
                response = client.predict_sequence_index(
                    index=int(index),
                    model_name=selected_model,
                )
                render_prediction_response(response)

        elif mode == "Feature-window JSON":
            st.markdown(
                "Upload a JSON request matching `/predict`: "
                "`model_name`, `x_5m`, and for multi-input models `x_15m`, `x_1h`."
            )
            uploaded = st.file_uploader("Prediction JSON", type=["json"])
            payload = load_json_upload(uploaded)

            if payload is not None:
                payload["model_name"] = payload.get("model_name") or selected_model
                st.json(payload)

            if st.button("Submit JSON", type="primary", disabled=payload is None):
                response = client.predict(payload)
                render_prediction_response(response)

        else:
            st.markdown(
                "Upload a JSON request matching `/predict/from-candles`: "
                "`model_name`, `candles_5m`, and for multi-input models "
                "`candles_15m`, `candles_1h`. Each candle needs timestamp, "
                "open, high, low, close, volume."
            )
            uploaded = st.file_uploader("Raw candle JSON", type=["json"])
            payload = load_json_upload(uploaded)

            if payload is not None:
                payload["model_name"] = payload.get("model_name") or selected_model
                st.json(payload)

            if st.button(
                "Submit Candles",
                type="primary",
                disabled=payload is None,
            ):
                response = client.predict_from_candles(payload)
                render_prediction_response(response)

    with tab_models:
        st.subheader("Model Performance")
        render_model_cards(models)
        st.divider()
        render_metrics_chart(models)

    with tab_contract:
        st.subheader("Model Contract")
        metadata = client.model_metadata(selected_model)
        cols = st.columns(3)
        cols[0].metric("Model Type", metadata["model_type"])
        cols[1].metric("Features", len(metadata["feature_columns"]))
        target = metadata.get("target_spec", {})
        cols[2].metric("Horizon", target.get("horizon_minutes", "n/a"))

        st.markdown("#### Sequence Config")
        st.json(metadata["metadata"].get("sequence_config", {}))

        st.markdown("#### Feature Columns")
        st.dataframe(
            pd.DataFrame({"feature": metadata["feature_columns"]}),
            use_container_width=True,
        )

        st.markdown("#### Target")
        st.json(metadata.get("target_spec", {}))

    with tab_reports:
        st.subheader("Local Report Artifacts")
        report_root = Path("reports/pipeline_visualizations")

        if not report_root.exists():
            st.info("No local visualization reports found.")
            return

        pngs = sorted(report_root.rglob("*.png"))
        selected = st.selectbox(
            "Plot",
            [str(p.relative_to(report_root)) for p in pngs],
        )

        if selected:
            st.image(str(report_root / selected), use_container_width=True)


if __name__ == "__main__":
    main()
