import subprocess
import sys
from pathlib import Path

from src.utils.logger import get_logger


logger = get_logger()

PROJECT_ROOT = Path(__file__).resolve().parent


def run_stage(name: str, command: str):
    """
    Run one pipeline stage as a subprocess.

    Keeps stages isolated and makes failures explicit.
    """

    logger.info("=" * 80)
    logger.info(f"🚀 START STAGE: {name}")
    logger.info("=" * 80)

    logger.info(f"Command: {command}")

    result = subprocess.run(
        command,
        shell=True,
        cwd=PROJECT_ROOT,
    )

    if result.returncode != 0:
        logger.error("=" * 80)
        logger.error(f"❌ FAILED STAGE: {name}")
        logger.error(f"Exit code: {result.returncode}")
        logger.error("=" * 80)
        sys.exit(result.returncode)

    logger.info("=" * 80)
    logger.info(f"✅ DONE STAGE: {name}")
    logger.info("=" * 80)


def main():
    logger.info("=" * 80)
    logger.info("XAU MULTI-MODEL VOLATILITY FORECASTING PIPELINE")
    logger.info("=" * 80)

    # -------------------------------------------------
    # DATA + FEATURE PIPELINE
    # -------------------------------------------------
    run_stage(
        name="feature_pipeline",
        command="python -m src.pipelines.build_feature_pipeline",
    )

    run_stage(
        name="sequence_pipeline",
        command="python -m src.sequence.builders.multi_time_frame_builder",
    )

    run_stage(
        name="split_pipeline",
        command="python -m src.data.splitters.time_series_split",
    )

    # -------------------------------------------------
    # MODEL TRAINING + EVALUATION
    # -------------------------------------------------
    models = [
        {
            "name": "lstm",
            "module": "src.training.train_lstm",
        },
        # {
        #     "name": "multibranch_lstm",
        #     "module": "src.training.train_multibranch_lstm",
        # },
        # {
        #     "name": "tcn",
        #     "module": "src.training.train_tcn",
        # },
    ]

    for model in models:

        model_name = model["name"]
        train_module = model["module"]

        run_stage(
            name=f"training:{model_name}",
            command=f"python -m {train_module}",
        )

        run_stage(
            name=f"evaluation:{model_name}",
            command=(
                "python -m src.evaluation.run_evaluation "
                f"--model-name {model_name} "
                "--split validation"
            ),
        )

    logger.info("=" * 80)
    logger.info("ALL MODELS COMPLETED SUCCESSFULLY")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()