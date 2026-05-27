import json
import shutil
from pathlib import Path

from src.utils.logger import get_logger


logger = get_logger()


def load_sequence_metadata():
    path = Path("data/sequences/metadata.json")

    if not path.exists():
        logger.warning(f"Sequence metadata not found: {path}")
        return {}

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_model_artifact_bundle(
    model_name: str,
    checkpoint_path: Path,
    scaler_path: Path,
    config_path: Path,
    sequence_metadata: dict,
    model_type: str,
    training_config: dict,
):
    bundle_dir = Path("artifacts") / "model_bundles" / model_name
    bundle_dir.mkdir(parents=True, exist_ok=True)

    if checkpoint_path.exists():
        shutil.copy2(checkpoint_path, bundle_dir / "model.pt")
    else:
        logger.warning(f"Checkpoint not found for bundle: {checkpoint_path}")

    if config_path.exists():
        shutil.copy2(config_path, bundle_dir / "model_config.yaml")

    if scaler_path and scaler_path.exists():
        shutil.copy2(scaler_path, bundle_dir / "scaler.joblib")

    feature_columns = sequence_metadata.get("feature_columns", [])
    target = sequence_metadata.get("target", {})
    sequence_config = sequence_metadata.get("sequence_config", {})

    with open(bundle_dir / "feature_columns.json", "w", encoding="utf-8") as f:
        json.dump(feature_columns, f, indent=4)

    with open(bundle_dir / "target_spec.json", "w", encoding="utf-8") as f:
        json.dump(target, f, indent=4)

    metadata = {
        "model_name": model_name,
        "model_type": model_type,
        "checkpoint": "model.pt",
        "model_config": "model_config.yaml",
        "scaler": "scaler.joblib" if scaler_path else None,
        "feature_columns": "feature_columns.json",
        "target_spec": "target_spec.json",
        "sequence_config": sequence_config,
        "training": training_config,
    }

    with open(bundle_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    logger.info(f"Saved model artifact bundle: {bundle_dir}")
    return bundle_dir
