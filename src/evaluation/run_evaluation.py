import argparse
from pathlib import Path
from typing import Dict, Any

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from src.evaluation.evaluator import evaluate_model
from src.models.deep_learning.tcn_model import TCNModel
from src.models.deep_learning.lstm_model import LSTMModel
from src.models.deep_learning.gru_model import GRUModel
from src.models.deep_learning.multibranch_lstm import MultiBranchLSTM
from src.models.deep_learning.bidirectional_multibranch_lstm import (
    BidirectionalMultiBranchLSTM,
)
from src.models.transformers.transformer_model import TransformerModel
from src.data.scalers.rubost_scaler_pipeline import MultiTimeframeScalerPipeline
from src.preprocessing.scaling import LeakageSafeScaler
from src.utils.config import load_yaml
from src.utils.logger import get_logger


logger = get_logger()


# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SEQUENCE_DIR = PROJECT_ROOT / "data" / "sequences"
SPLIT_DIR = PROJECT_ROOT / "data" / "splits"
MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"


# =========================================================
# MODEL REGISTRY
# =========================================================

MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "tcn": {
        "config_path": PROJECT_ROOT / "src" / "models" / "tcn.yaml",
        "checkpoint_path": MODEL_DIR / "tcn_best.pt",
        "model_type": "single",
        "class": TCNModel,
    },
    "lstm": {
        "config_path": PROJECT_ROOT / "src" / "models" / "lstm.yaml",
        "checkpoint_path": MODEL_DIR / "lstm_best.pt",
        "model_type": "single",
        "class": LSTMModel,
    },
    "gru": {
        "config_path": PROJECT_ROOT / "src" / "models" / "gru.yaml",
        "checkpoint_path": MODEL_DIR / "gru_best.pt",
        "model_type": "single",
        "class": GRUModel,
    },
    "transformer": {
        "config_path": PROJECT_ROOT / "src" / "models" / "transformer.yaml",
        "checkpoint_path": MODEL_DIR / "transformer_best.pt",
        "model_type": "single",
        "class": TransformerModel,
    },
    "multibranch_lstm": {
        "config_path": PROJECT_ROOT / "src" / "models" / "multibranch_lstm.yaml",
        "checkpoint_path": MODEL_DIR / "best_multibranch_lstm.pt",
        "model_type": "multi",
        "class": MultiBranchLSTM,
    },
    "bidirectional_multibranch_lstm": {
        "config_path": PROJECT_ROOT
        / "src"
        / "models"
        / "bidirectional_multibranch_lstm.yaml",
        "checkpoint_path": MODEL_DIR / "bidirectional_multibranch_lstm_best.pt",
        "model_type": "multi",
        "class": BidirectionalMultiBranchLSTM,
    },
}


# =========================================================
# DATASETS
# =========================================================

class SingleStreamEvalDataset(Dataset):
    """
    Evaluation dataset for single-input models:
    - TCN
    - LSTM
    - future GRU
    - future Transformer
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
    ):
        if len(x) != len(y):
            raise ValueError(
                f"Length mismatch | x={len(x)} | y={len(y)}"
            )

        self.x = torch.as_tensor(
            x,
            dtype=torch.float32,
        )

        self.y = torch.as_tensor(
            y,
            dtype=torch.float32,
        )

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return {
            "x": self.x[idx],
            "y": self.y[idx],
        }


class MultiTimeframeEvalDataset(Dataset):
    """
    Evaluation dataset for multi-timeframe models:
    - MultiBranchLSTM
    - future MultiBranchTCN
    - future MultiBranchGRU
    - future MultiBranchTransformer
    """

    def __init__(
        self,
        x_5m: np.ndarray,
        x_15m: np.ndarray,
        x_1h: np.ndarray,
        y: np.ndarray,
    ):
        n = len(y)

        if not (
            len(x_5m) == len(x_15m) == len(x_1h) == n
        ):
            raise ValueError(
                "Length mismatch in multi-timeframe evaluation data | "
                f"x_5m={len(x_5m)} | "
                f"x_15m={len(x_15m)} | "
                f"x_1h={len(x_1h)} | "
                f"y={n}"
            )

        self.x_5m = torch.as_tensor(
            x_5m,
            dtype=torch.float32,
        )

        self.x_15m = torch.as_tensor(
            x_15m,
            dtype=torch.float32,
        )

        self.x_1h = torch.as_tensor(
            x_1h,
            dtype=torch.float32,
        )

        self.y = torch.as_tensor(
            y,
            dtype=torch.float32,
        )

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return {
            "x_5m": self.x_5m[idx],
            "x_15m": self.x_15m[idx],
            "x_1h": self.x_1h[idx],
            "y": self.y[idx],
        }


# =========================================================
# HELPERS
# =========================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate trained volatility forecasting models."
    )

    parser.add_argument(
        "--model-name",
        type=str,
        default="tcn",
        choices=list(MODEL_REGISTRY.keys()),
        help="Model name to evaluate.",
    )

    parser.add_argument(
        "--split",
        type=str,
        default="validation",
        choices=["train", "validation", "val", "test"],
        help="Dataset split to evaluate.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Evaluation batch size.",
    )

    return parser.parse_args()


def normalize_split_name(split: str) -> str:
    split = split.lower().strip()

    if split == "val":
        return "validation"

    return split


def get_split_indices(split: str) -> np.ndarray:
    split = normalize_split_name(split)

    if split == "train":
        path = SPLIT_DIR / "train_idx.npy"
    elif split == "validation":
        path = SPLIT_DIR / "val_idx.npy"
    elif split == "test":
        path = SPLIT_DIR / "test_idx.npy"
    else:
        raise ValueError(f"Unsupported split: {split}")

    if not path.exists():
        raise FileNotFoundError(
            f"Split index file not found: {path}"
        )

    indices = np.load(path)

    logger.info(
        f"Loaded split indices | split={split} | "
        f"samples={len(indices):,} | path={path}"
    )

    return indices


def load_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: Path,
    device: str,
) -> torch.nn.Module:
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    logger.info(f"Loading checkpoint: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        epoch = checkpoint.get("epoch", None)
        val_loss = checkpoint.get("val_loss", None)

        logger.info(
            f"Checkpoint metadata | epoch={epoch} | val_loss={val_loss}"
        )

    elif isinstance(checkpoint, dict):
        # Fallback for direct state_dict checkpoints
        state_dict = checkpoint
        logger.warning(
            "Checkpoint does not contain 'model_state_dict'. "
            "Treating checkpoint as raw state_dict."
        )

    else:
        raise ValueError(
            f"Unsupported checkpoint format: {type(checkpoint)}"
        )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    logger.info("Checkpoint loaded successfully")

    return model


def build_model(
    model_name: str,
    config: Dict[str, Any],
) -> torch.nn.Module:
    model_cfg = config["model"]

    if model_name == "tcn":
        return TCNModel(
            input_dim=model_cfg["input_dim"],
            channels=model_cfg["channels"],
            kernel_size=model_cfg["kernel_size"],
            dropout=model_cfg["dropout"],
            output_dim=model_cfg.get("output_dim", 1),
        )

    if model_name == "lstm":
        return LSTMModel(
            input_dim=model_cfg["input_dim"],
            hidden_dim=model_cfg["hidden_dim"],
            num_layers=model_cfg["num_layers"],
            dropout=model_cfg["dropout"],
            output_dim=model_cfg.get("output_dim", 1),
        )

    if model_name == "gru":
        return GRUModel(
            input_dim=model_cfg["input_dim"],
            hidden_dim=model_cfg["hidden_dim"],
            num_layers=model_cfg["num_layers"],
            dropout=model_cfg["dropout"],
            output_dim=model_cfg.get("output_dim", 1),
        )

    if model_name == "transformer":
        return TransformerModel(
            input_dim=model_cfg["input_dim"],
            d_model=model_cfg["d_model"],
            nhead=model_cfg["nhead"],
            num_layers=model_cfg["num_layers"],
            dropout=model_cfg["dropout"],
            output_dim=model_cfg.get("output_dim", 1),
        )

    if model_name == "multibranch_lstm":
        return MultiBranchLSTM(
            input_dim=model_cfg["input_dim"],
            hidden_dim=model_cfg["hidden_dim"],
            fusion_dim=model_cfg["fusion_dim"],
            dropout=model_cfg["dropout"],
        )

    if model_name == "bidirectional_multibranch_lstm":
        return BidirectionalMultiBranchLSTM(
            input_dim=model_cfg["input_dim"],
            hidden_dim=model_cfg["hidden_dim"],
            fusion_dim=model_cfg["fusion_dim"],
            dropout=model_cfg["dropout"],
        )

    raise ValueError(f"Unsupported model: {model_name}")


def load_sequence_array(name: str) -> np.ndarray:
    path = SEQUENCE_DIR / name

    if not path.exists():
        raise FileNotFoundError(
            f"Sequence file not found: {path}"
        )

    arr = np.load(path)

    logger.info(
        f"Loaded sequence array | {name} | "
        f"shape={arr.shape} | path={path}"
    )

    return arr


def maybe_scale_single_stream(model_name: str, x: np.ndarray) -> np.ndarray:
    scaler_path = MODEL_DIR / f"{model_name}_scaler.joblib"

    if not scaler_path.exists():
        logger.warning(
            f"No scaler found for {model_name}; evaluating raw sequence input"
        )
        return x

    scaler = LeakageSafeScaler.load(str(scaler_path))
    scaled = scaler.transform(x).astype(np.float32)

    logger.info(f"Applied evaluation scaler: {scaler_path}")

    return scaled


def maybe_scale_multi_stream(
    model_name: str,
    x_5m: np.ndarray,
    x_15m: np.ndarray,
    x_1h: np.ndarray,
):
    scaler_path = MODEL_DIR / f"{model_name}_scaler.joblib"

    if not scaler_path.exists():
        logger.warning(
            f"No scaler found for {model_name}; evaluating raw sequence input"
        )
        return x_5m, x_15m, x_1h

    scaler = MultiTimeframeScalerPipeline()
    scaler.load(str(scaler_path))

    logger.info(f"Applied multi-timeframe evaluation scaler: {scaler_path}")

    return (
        scaler.transform(x_5m).astype(np.float32),
        scaler.transform(x_15m).astype(np.float32),
        scaler.transform(x_1h).astype(np.float32),
    )


def build_eval_loader(
    model_name: str,
    model_type: str,
    split_indices: np.ndarray,
    batch_size: int,
) -> DataLoader:
    y = load_sequence_array("y.npy")

    if model_type == "single":
        x_5m = load_sequence_array("x_5m.npy")
        x_5m = maybe_scale_single_stream(model_name, x_5m)

        dataset = SingleStreamEvalDataset(
            x=x_5m[split_indices],
            y=y[split_indices],
        )

    elif model_type == "multi":
        x_5m = load_sequence_array("x_5m.npy")
        x_15m = load_sequence_array("x_15m.npy")
        x_1h = load_sequence_array("x_1h.npy")
        x_5m, x_15m, x_1h = maybe_scale_multi_stream(
            model_name,
            x_5m,
            x_15m,
            x_1h,
        )

        dataset = MultiTimeframeEvalDataset(
            x_5m=x_5m[split_indices],
            x_15m=x_15m[split_indices],
            x_1h=x_1h[split_indices],
            y=y[split_indices],
        )

    else:
        raise ValueError(
            f"Unsupported model_type={model_type} for model={model_name}"
        )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    logger.info(
        f"Evaluation DataLoader ready | "
        f"model={model_name} | "
        f"type={model_type} | "
        f"samples={len(dataset):,} | "
        f"batch_size={batch_size}"
    )

    return loader


# =========================================================
# MAIN
# =========================================================

def main():
    args = parse_args()

    model_name = args.model_name.lower()
    split = normalize_split_name(args.split)

    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model_name={model_name}. "
            f"Available: {list(MODEL_REGISTRY.keys())}"
        )

    registry_item = MODEL_REGISTRY[model_name]

    logger.info("=" * 80)
    logger.info("Evaluation Entry Point")
    logger.info("=" * 80)
    logger.info(f"Model name : {model_name}")
    logger.info(f"Split      : {split}")
    logger.info(f"Project    : {PROJECT_ROOT}")
    logger.info("=" * 80)

    config_path = registry_item["config_path"]
    checkpoint_path = registry_item["checkpoint_path"]
    model_type = registry_item["model_type"]

    if not config_path.exists():
        raise FileNotFoundError(
            f"Model config not found: {config_path}"
        )

    config = load_yaml(str(config_path))

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    logger.info(f"Using device: {device}")

    model = build_model(
        model_name=model_name,
        config=config,
    )

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    logger.info(
        f"Initialized model | "
        f"name={model_name} | "
        f"params={total_params:,}"
    )

    model = load_checkpoint(
        model=model,
        checkpoint_path=checkpoint_path,
        device=device,
    )

    split_indices = get_split_indices(split)

    loader = build_eval_loader(
        model_name=model_name,
        model_type=model_type,
        split_indices=split_indices,
        batch_size=args.batch_size,
    )

    evaluate_model(
        model=model,
        loader=loader,
        device=device,
        model_name=model_name,
        split=split,
    )

    logger.info("=" * 80)
    logger.info(
        f"Evaluation completed | model={model_name} | split={split}"
    )
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
