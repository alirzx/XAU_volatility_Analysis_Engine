from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def save_prediction_vs_target_plot(
    predictions,
    targets,
    output_dir,
):

    output_dir = Path(output_dir)

    plt.figure(figsize=(14, 6))

    plt.plot(
        targets[:1000],
        label="Target",
    )

    plt.plot(
        predictions[:1000],
        label="Prediction",
    )

    plt.legend()

    plt.title(
        "Prediction vs Target"
    )

    plt.tight_layout()

    path = (
        output_dir
        / "prediction_vs_target.png"
    )

    plt.savefig(path)

    plt.close()

    return path


def save_residual_distribution_plot(
    predictions,
    targets,
    output_dir,
):

    residuals = predictions - targets

    plt.figure(figsize=(10, 6))

    plt.hist(
        residuals,
        bins=100,
    )

    plt.title(
        "Residual Distribution"
    )

    plt.tight_layout()

    path = (
        Path(output_dir)
        / "residual_distribution.png"
    )

    plt.savefig(path)

    plt.close()

    return path


def save_residual_timeseries_plot(
    predictions,
    targets,
    output_dir,
):

    residuals = predictions - targets

    plt.figure(figsize=(14, 6))

    plt.plot(residuals[:2000])

    plt.title(
        "Residual Time Series"
    )

    plt.tight_layout()

    path = (
        Path(output_dir)
        / "residual_timeseries.png"
    )

    plt.savefig(path)

    plt.close()

    return path


def save_prediction_scatter_plot(
    predictions,
    targets,
    output_dir,
):
    output_dir = Path(output_dir)

    plt.figure(figsize=(7, 7))
    plt.scatter(targets, predictions, s=8, alpha=0.25)

    lower = min(np.min(targets), np.min(predictions))
    upper = max(np.max(targets), np.max(predictions))
    plt.plot([lower, upper], [lower, upper], color="black", linewidth=1)

    plt.title("Prediction Scatter")
    plt.xlabel("Target")
    plt.ylabel("Prediction")
    plt.tight_layout()

    path = output_dir / "prediction_scatter.png"
    plt.savefig(path)
    plt.close()

    return path


def save_rolling_error_plot(
    predictions,
    targets,
    output_dir,
    window=250,
):
    output_dir = Path(output_dir)
    errors = np.abs(predictions - targets)

    if len(errors) < window:
        rolling = errors
    else:
        rolling = np.convolve(errors, np.ones(window) / window, mode="valid")

    plt.figure(figsize=(14, 6))
    plt.plot(rolling)
    plt.title(f"Rolling MAE Window={window}")
    plt.xlabel("Sample")
    plt.ylabel("MAE")
    plt.tight_layout()

    path = output_dir / "rolling_mae.png"
    plt.savefig(path)
    plt.close()

    return path


def save_direction_confusion_plot(
    predictions,
    targets,
    output_dir,
):
    output_dir = Path(output_dir)

    target_sign = np.sign(targets)
    pred_sign = np.sign(predictions)

    matrix = np.zeros((2, 2), dtype=int)
    matrix[0, 0] = np.sum((target_sign <= 0) & (pred_sign <= 0))
    matrix[0, 1] = np.sum((target_sign <= 0) & (pred_sign > 0))
    matrix[1, 0] = np.sum((target_sign > 0) & (pred_sign <= 0))
    matrix[1, 1] = np.sum((target_sign > 0) & (pred_sign > 0))

    plt.figure(figsize=(6, 5))
    plt.imshow(matrix, cmap="Blues")
    plt.xticks([0, 1], ["Pred contraction", "Pred expansion"], rotation=20)
    plt.yticks([0, 1], ["True contraction", "True expansion"])

    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(matrix[i, j]), ha="center", va="center")

    plt.title("Volatility Direction Confusion")
    plt.tight_layout()

    path = output_dir / "direction_confusion.png"
    plt.savefig(path)
    plt.close()

    return path
