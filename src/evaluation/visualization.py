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