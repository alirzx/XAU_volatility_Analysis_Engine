import subprocess
import sys
from pathlib import Path
from src.utils.logger import get_logger

logger = get_logger()

PROJECT_ROOT = Path(__file__).resolve().parent


def run_stage(name: str, command: str):
    logger.info(f"🚀 {name}")
    result = subprocess.run(command, shell=True, cwd=PROJECT_ROOT)

    if result.returncode != 0:
        logger.error(f"❌ Failed: {name}")
        sys.exit(1)

    logger.info(f"✅ Done: {name}")


def main():
    logger.info("XAU MULTI-MODEL PIPELINE")

    run_stage("feature_pipeline", "python -m src.pipelines.build_feature_pipeline")

    run_stage("sequence_pipeline", "python -m src.sequence.builders.multi_time_frame_builder")

    run_stage("split_pipeline", "python -m src.data.splitters.time_series_split")

    #  MULTI MODEL TRAINING
    models = [
        #"src.training.train_lstm",
        #"src.training.train_multibranch_lstm",
        "src.training.train_tcn"
    ]

    for m in models:
        run_stage(f"training:{m}", f"python -m {m}")

    run_stage("evaluation", "python -m src.evaluation.run_evaluation")

    logger.info("ALL MODELS COMPLETED")


if __name__ == "__main__":
    main()