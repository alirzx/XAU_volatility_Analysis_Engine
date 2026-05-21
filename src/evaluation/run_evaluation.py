import json
from pathlib import Path

import numpy as np

from src.evaluation.metrics.regression_metrics import RegressionMetrics


def evaluate(y_true, y_pred, output_path):
    metrics = {
        "rmse": RegressionMetrics.rmse(y_true, y_pred),
        "mae": RegressionMetrics.mae(y_true, y_pred),
        "r2": RegressionMetrics.r2(y_true, y_pred),
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=4)

    print(metrics)