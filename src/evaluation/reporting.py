import json
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger


# =========================================================
# METRICS SAVING
# =========================================================
def save_metrics(metrics, output_dir):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / "metrics.json"

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    return metrics_path


# =========================================================
# PREDICTIONS
# =========================================================
def save_predictions(predictions, targets, output_dir):

    output_dir = Path(output_dir)

    df = pd.DataFrame({
        "target": targets,
        "prediction": predictions,
    })

    path = output_dir / "predictions.csv"
    df.to_csv(path, index=False)

    return path


# =========================================================
# RESIDUALS
# =========================================================
def save_residuals(predictions, targets, output_dir):

    output_dir = Path(output_dir)

    residuals = predictions - targets

    df = pd.DataFrame({
        "target": targets,
        "prediction": predictions,
        "residual": residuals,
    })

    path = output_dir / "residuals.csv"
    df.to_csv(path, index=False)

    return path


# =========================================================
# DIAGNOSTICS (FIXED SAFETY CONTRACT)
# =========================================================
def save_diagnostics(metrics, output_dir):

    def safe_get(key, default=0.0):
        return metrics.get(key, default)

    diagnostics = {
        "prediction_mean": metrics["prediction_distribution"]["mean"],
        "prediction_std": metrics["prediction_distribution"]["std"],

        "target_mean": metrics["target_distribution"]["mean"],
        "target_std": metrics["target_distribution"]["std"],

        "residual_std": safe_get("residual_std"),
        "bias": safe_get("bias"),

        # FIX: support BOTH naming conventions
        "direction_accuracy": safe_get(
            "direction_accuracy",
            safe_get("volatility_direction_accuracy", 0.0)
        ),
    }

    path = Path(output_dir) / "diagnostics.json"

    with open(path, "w") as f:
        json.dump(diagnostics, f, indent=4)

    return path


# =========================================================
# SUMMARY (FIXED BACKWARD COMPATIBILITY)
# =========================================================
def save_summary(
    metrics,
    output_dir,
    model_name="TCN",
    split="Validation",
    samples=0,
):

    output_dir = Path(output_dir)

    summary = f"""
================================================================================
Evaluation Phase
================================================================================

Model           : {model_name}
Dataset Split   : {split}
Samples         : {samples:,}

----------------------------------------
Regression Metrics
----------------------------------------
MAE             : {metrics['mae']:.6f}
RMSE            : {metrics['rmse']:.6f}
R²              : {metrics['r2']:.6f}
Correlation     : {metrics['correlation']:.6f}
Bias            : {metrics['bias']:+.6f}

----------------------------------------
Distribution Diagnostics
----------------------------------------
Pred Mean       : {metrics['prediction_distribution']['mean']:.6f}
Pred Std        : {metrics['prediction_distribution']['std']:.6f}
Target Mean     : {metrics['target_distribution']['mean']:.6f}
Target Std      : {metrics['target_distribution']['std']:.6f}

----------------------------------------
Vol accuracy
----------------------------------------
Vol Dir Acc     : {metrics.get('volatility_direction_accuracy', metrics.get('direction_accuracy', 0.0)):.6f}
Spearman Corr   : {metrics['spearman_correlation']:.6f}

----------------------------------------
Artifacts Saved
----------------------------------------
metrics.json
predictions.csv
diagnostics.json
plots/

================================================================================
"""

    path = output_dir / "summary.txt"

    with open(path, "w", encoding="utf-8") as f:
        f.write(summary)

    logger.info(summary)

    return path