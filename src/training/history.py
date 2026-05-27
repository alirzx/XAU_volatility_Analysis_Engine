from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.utils.logger import get_logger


logger = get_logger()


def save_training_history(history, model_name: str):
    output_dir = Path("artifacts") / "training" / model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(history)
    csv_path = output_dir / "history.csv"
    df.to_csv(csv_path, index=False)

    if not df.empty:
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(df["epoch"], df["train_loss"], label="Train loss")
        ax.plot(df["epoch"], df["val_loss"], label="Validation loss")
        ax.set_title(f"{model_name.upper()} Training Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Huber loss")
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_dir / "loss_curve.png", dpi=200)
        plt.close(fig)

        if "grad_norm" in df.columns:
            fig, ax = plt.subplots(figsize=(12, 5))
            ax.plot(df["epoch"], df["grad_norm"], label="Gradient norm")
            ax.set_title(f"{model_name.upper()} Gradient Norm")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Clipped norm")
            ax.grid(alpha=0.25)
            fig.tight_layout()
            fig.savefig(output_dir / "grad_norm.png", dpi=200)
            plt.close(fig)

    logger.info(f"Saved training history artifacts: {output_dir}")
    return output_dir
