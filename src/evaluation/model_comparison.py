import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

import pandas as pd

from src.utils.logger import get_logger


logger = get_logger()
PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_ROOT = PROJECT_ROOT / "artifacts" / "evaluation"
MODEL_BUNDLE_ROOT = PROJECT_ROOT / "artifacts" / "model_bundles"


METRIC_COLUMNS = [
    "mae",
    "mse",
    "rmse",
    "r2",
    "correlation",
    "spearman_correlation",
    "volatility_direction_accuracy",
    "bias",
    "residual_std",
    "volatility_ratio_mae",
    "volatility_ratio_rmse",
    "volatility_change_pct_mae",
    "volatility_change_pct_rmse",
]


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _available_models() -> List[str]:
    if not MODEL_BUNDLE_ROOT.exists():
        return []

    return sorted(
        p.name
        for p in MODEL_BUNDLE_ROOT.iterdir()
        if p.is_dir() and (p / "metadata.json").exists()
    )


def _flatten_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
    row = {key: metrics.get(key) for key in METRIC_COLUMNS}
    transformed = metrics.get("transformed_scale", {})
    row.update(
        {
            "volatility_ratio_mae": transformed.get("volatility_ratio_mae"),
            "volatility_ratio_rmse": transformed.get("volatility_ratio_rmse"),
            "volatility_change_pct_mae": transformed.get(
                "volatility_change_pct_mae"
            ),
            "volatility_change_pct_rmse": transformed.get(
                "volatility_change_pct_rmse"
            ),
        }
    )
    return row


def build_comparison(
    split: str,
    models: Iterable[str] | None = None,
    evaluation_root: Path = EVALUATION_ROOT,
) -> pd.DataFrame:
    rows = []
    missing = []
    model_names = list(models) if models else _available_models()

    for model_name in model_names:
        metrics_path = evaluation_root / model_name / split / "metrics.json"
        if not metrics_path.exists():
            missing.append(model_name)
            continue

        metrics = _load_json(metrics_path)
        row = {
            "model_name": model_name,
            "split": split,
            "metrics_path": str(metrics_path),
        }
        row.update(_flatten_metrics(metrics))
        rows.append(row)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(
            by=["rmse", "mae"],
            ascending=[True, True],
            na_position="last",
        ).reset_index(drop=True)
        df.insert(0, "rank", range(1, len(df) + 1))

    if missing:
        logger.warning(
            f"Missing {split} evaluation metrics for models: {', '.join(missing)}"
        )

    return df


def write_comparison_artifacts(
    models: Iterable[str] | None = None,
    evaluation_root: Path = EVALUATION_ROOT,
) -> Dict[str, Any]:
    evaluation_root.mkdir(parents=True, exist_ok=True)
    validation_df = build_comparison("validation", models, evaluation_root)
    test_df = build_comparison("test", models, evaluation_root)

    validation_path = evaluation_root / "model_comparison_validation.csv"
    test_path = evaluation_root / "model_comparison_test.csv"
    validation_df.to_csv(validation_path, index=False)
    test_df.to_csv(test_path, index=False)

    best_validation = (
        validation_df.iloc[0].to_dict()
        if not validation_df.empty
        else None
    )
    best_test = test_df.iloc[0].to_dict() if not test_df.empty else None

    report = {
        "selection_metric": "rmse",
        "selection_split": "validation",
        "best_validation_model": best_validation,
        "best_test_model": best_test,
        "validation_comparison": str(validation_path),
        "test_comparison": str(test_path),
        "models_compared": list(models) if models else _available_models(),
    }

    report_path = evaluation_root / "final_model_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, default=str)

    logger.info(f"Wrote model comparison: {validation_path}")
    logger.info(f"Wrote model comparison: {test_path}")
    logger.info(f"Wrote final model report: {report_path}")

    return report


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build cross-model evaluation comparison artifacts."
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional explicit model names. Defaults to available model bundles.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    write_comparison_artifacts(models=args.models)


if __name__ == "__main__":
    main()
