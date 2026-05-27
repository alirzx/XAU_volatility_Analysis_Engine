from pathlib import Path

from src.evaluation.metrics import (
    RegressionMetrics,
)

from src.evaluation.prediction_collector import (
    collect_predictions,
)

from src.evaluation.reporting import (
    save_diagnostics,
    save_metrics,
    save_predictions,
    save_residuals,
    save_summary,
)

from src.evaluation.visualization import (
    save_direction_confusion_plot,
    save_prediction_vs_target_plot,
    save_prediction_scatter_plot,
    save_rolling_error_plot,
    save_residual_distribution_plot,
    save_residual_timeseries_plot,
)


def evaluate_model(
    model,
    loader,
    device="cpu",
    model_name=None,
    split="validation",
):
    if model_name is None:
        model_name = model.__class__.__name__.lower()

    output_dir = (
        Path("artifacts")
        / "evaluation"
        / model_name.lower()
        / split.lower()
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    collected = collect_predictions(
        model=model,
        loader=loader,
        device=device,
    )

    predictions = collected["predictions"]
    targets = collected["targets"]

    metrics = RegressionMetrics.compute_all(
        y_true=targets,
        y_pred=predictions,
    )

    save_metrics(
        metrics,
        output_dir,
    )

    save_predictions(
        predictions,
        targets,
        output_dir,
    )

    save_residuals(
        predictions,
        targets,
        output_dir,
    )

    save_diagnostics(
        metrics,
        output_dir,
    )

    save_prediction_vs_target_plot(
        predictions,
        targets,
        output_dir,
    )

    save_residual_distribution_plot(
        predictions,
        targets,
        output_dir,
    )

    save_residual_timeseries_plot(
        predictions,
        targets,
        output_dir,
    )

    save_prediction_scatter_plot(
        predictions,
        targets,
        output_dir,
    )

    save_rolling_error_plot(
        predictions,
        targets,
        output_dir,
    )

    save_direction_confusion_plot(
        predictions,
        targets,
        output_dir,
    )

    save_summary(
        metrics=metrics,
        output_dir=output_dir,
        model_name=model_name.upper(),
        split=split.capitalize(),
        samples=len(targets),
    )

    return {
        "metrics": metrics,
        "predictions": predictions,
        "targets": targets,
        "output_dir": str(output_dir),
    }
