from src.evaluation.evaluator import evaluate_model


def main():
    """
    Entry point for evaluation stage.
    This file is intentionally minimal so it can be called via:

    python -m src.evaluation.run_evaluation
    """

    # You must adapt this import to your real training artifacts
    # (model + dataloader loading logic should already exist elsewhere)

    from src.training.engine.trainer import Trainer
    from src.models.deep_learning.tcn_model import TCNModel
    from torch.utils.data import DataLoader
    import torch
    import numpy as np
    from pathlib import Path

    # -------------------------------------------------
    # Load model config (reuse same as training)
    # -------------------------------------------------
    import yaml

    config_path = Path("src/models/tcn.yaml")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    model_cfg = config["model"]

    # -------------------------------------------------
    # Dummy/replace: load model checkpoint
    # -------------------------------------------------
    model = TCNModel(
        input_dim=model_cfg["input_dim"],
        channels=model_cfg["channels"],
        kernel_size=model_cfg["kernel_size"],
        dropout=model_cfg["dropout"],
        output_dim=model_cfg["output_dim"],
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    # -------------------------------------------------
    # Load evaluation dataset
    # -------------------------------------------------
    x = np.load("data/sequences/x_5m.npy")
    y = np.load("data/sequences/y.npy")

    val_idx = np.load("data/splits/val_idx.npy")

    from torch.utils.data import Dataset

    class EvalDataset(Dataset):
        def __init__(self, x, y):
            self.x = torch.tensor(x, dtype=torch.float32)
            self.y = torch.tensor(y, dtype=torch.float32)

        def __len__(self):
            return len(self.y)

        def __getitem__(self, idx):
            return {"x": self.x[idx], "y": self.y[idx]}

    dataset = EvalDataset(x[val_idx], y[val_idx])

    loader = DataLoader(dataset, batch_size=256, shuffle=False)

    # -------------------------------------------------
    # RUN EVALUATION PIPELINE
    # -------------------------------------------------
    evaluate_model(
        model=model,
        loader=loader,
        device=device,
        model_name="tcn",
        split="validation",
    )


if __name__ == "__main__":
    main()