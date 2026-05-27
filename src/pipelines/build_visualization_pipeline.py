import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils.config import load_yaml
from src.utils.logger import get_logger


logger = get_logger()


class VisualizationPipeline:
    def __init__(self):
        self.data_config = load_yaml("configs/data/data_config.yaml")
        self.raw_dir = Path(self.data_config["paths"]["raw_data_dir"])
        self.feature_dir = Path(self.data_config["paths"]["feature_dir"])
        self.sequence_dir = Path(self.data_config["paths"]["sequence_dir"])
        self.report_dir = Path("reports") / "pipeline_visualizations"
        self.report_dir.mkdir(parents=True, exist_ok=True)

        sns.set_theme(style="whitegrid")

    def run(self):
        logger.info("=" * 80)
        logger.info("PIPELINE VISUALIZATION START")
        logger.info("=" * 80)

        self.plot_raw_data("5m")
        self.plot_feature_data("5m")
        self.plot_sequence_data()
        self.plot_training_histories()
        self.plot_evaluation_metrics()

        logger.info(f"Pipeline visualizations saved: {self.report_dir}")

    def plot_raw_data(self, timeframe: str):
        file_name = self.data_config["csv_mapping"][timeframe]
        path = self.raw_dir / file_name

        if not path.exists():
            logger.warning(f"Raw file not found for visualization: {path}")
            return

        output_dir = self.report_dir / "raw" / timeframe
        output_dir.mkdir(parents=True, exist_ok=True)

        df = pd.read_csv(path, sep=";", low_memory=False)
        df.columns = [c.strip().lower() for c in df.columns]

        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
            df = df.dropna(subset=["date"]).sort_values("date")

        sample = df.tail(20000).copy()

        fig, ax = plt.subplots(figsize=(16, 6))
        ax.plot(sample["date"], sample["close"], linewidth=1.0)
        ax.set_title(f"Raw {timeframe} Close Price")
        ax.set_xlabel("Time")
        ax.set_ylabel("Close")
        fig.tight_layout()
        fig.savefig(output_dir / "raw_close_timeseries.png", dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(12, 5))
        sns.histplot(sample["close"], bins=100, kde=True, ax=ax)
        ax.set_title(f"Raw {timeframe} Close Distribution")
        fig.tight_layout()
        fig.savefig(output_dir / "raw_close_distribution.png", dpi=200)
        plt.close(fig)

        if "volume" in sample.columns:
            fig, ax = plt.subplots(figsize=(16, 5))
            ax.plot(sample["date"], sample["volume"], linewidth=0.8)
            ax.set_title(f"Raw {timeframe} Volume")
            ax.set_xlabel("Time")
            ax.set_ylabel("Volume")
            fig.tight_layout()
            fig.savefig(output_dir / "raw_volume_timeseries.png", dpi=200)
            plt.close(fig)

        price_cols = [c for c in ["open", "high", "low", "close"] if c in sample]
        if price_cols:
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.boxplot(data=sample[price_cols], ax=ax)
            ax.set_title(f"Raw {timeframe} OHLC Box Plot")
            fig.tight_layout()
            fig.savefig(output_dir / "raw_ohlc_boxplot.png", dpi=200)
            plt.close(fig)

        logger.info(f"Saved raw data visualizations: {output_dir}")

    def plot_feature_data(self, timeframe: str):
        path = self.feature_dir / timeframe / f"features_{timeframe}.parquet"

        if not path.exists():
            logger.warning(f"Feature file not found for visualization: {path}")
            return

        output_dir = self.report_dir / "features" / timeframe
        output_dir.mkdir(parents=True, exist_ok=True)

        df = pd.read_parquet(path).tail(100000)

        feature_cols = [c for c in df.columns if c != "y"]
        vol_cols = [c for c in feature_cols if c.startswith(("rv_", "std_", "parkinson_"))]
        ret_cols = [c for c in feature_cols if c.startswith(("ret_", "log_return"))]

        fig, ax = plt.subplots(figsize=(16, 6))
        ax.plot(df.index, df["y"], linewidth=0.8)
        ax.set_title(f"{timeframe} Target Time Series")
        ax.set_xlabel("Time")
        ax.set_ylabel("Relative future volatility")
        fig.tight_layout()
        fig.savefig(output_dir / "target_timeseries.png", dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 5))
        sns.histplot(df["y"], bins=120, kde=True, ax=ax)
        ax.set_title(f"{timeframe} Target Distribution")
        fig.tight_layout()
        fig.savefig(output_dir / "target_distribution.png", dpi=200)
        plt.close(fig)

        if vol_cols:
            fig, ax = plt.subplots(figsize=(14, 6))
            df[vol_cols].tail(5000).plot(ax=ax, linewidth=0.8)
            ax.set_title(f"{timeframe} Volatility Features")
            fig.tight_layout()
            fig.savefig(output_dir / "volatility_features_timeseries.png", dpi=200)
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(14, 6))
            sns.boxplot(data=df[vol_cols], ax=ax)
            ax.set_title(f"{timeframe} Volatility Feature Box Plot")
            ax.tick_params(axis="x", rotation=45)
            fig.tight_layout()
            fig.savefig(output_dir / "volatility_features_boxplot.png", dpi=200)
            plt.close(fig)

        if ret_cols:
            fig, ax = plt.subplots(figsize=(12, 6))
            sns.boxplot(data=df[ret_cols], ax=ax)
            ax.set_title(f"{timeframe} Return Feature Box Plot")
            ax.tick_params(axis="x", rotation=45)
            fig.tight_layout()
            fig.savefig(output_dir / "return_features_boxplot.png", dpi=200)
            plt.close(fig)

        corr_cols = feature_cols + ["y"]
        corr = df[corr_cols].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(14, 12))
        sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
        ax.set_title(f"{timeframe} Feature Correlation Matrix")
        fig.tight_layout()
        fig.savefig(output_dir / "feature_correlation_matrix.png", dpi=200)
        plt.close(fig)

        if "rv_48" in df.columns:
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.scatterplot(
                data=df.sample(min(len(df), 10000), random_state=42),
                x="rv_48",
                y="y",
                s=8,
                alpha=0.25,
                ax=ax,
            )
            ax.set_title(f"{timeframe} rv_48 vs Target")
            fig.tight_layout()
            fig.savefig(output_dir / "rv48_vs_target_scatter.png", dpi=200)
            plt.close(fig)

        logger.info(f"Saved feature visualizations: {output_dir}")

    def plot_sequence_data(self):
        y_path = self.sequence_dir / "y.npy"
        metadata_path = self.sequence_dir / "metadata.json"

        if not y_path.exists():
            logger.warning(f"Sequence target not found: {y_path}")
            return

        output_dir = self.report_dir / "sequences"
        output_dir.mkdir(parents=True, exist_ok=True)

        y = np.load(y_path, mmap_mode="r")

        fig, ax = plt.subplots(figsize=(16, 5))
        ax.plot(np.asarray(y[: min(len(y), 5000)]), linewidth=0.8)
        ax.set_title("Sequence Target Sample")
        ax.set_xlabel("Sample")
        ax.set_ylabel("Target")
        fig.tight_layout()
        fig.savefig(output_dir / "sequence_target_sample.png", dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 5))
        sns.histplot(np.asarray(y), bins=120, kde=True, ax=ax)
        ax.set_title("Sequence Target Distribution")
        fig.tight_layout()
        fig.savefig(output_dir / "sequence_target_distribution.png", dpi=200)
        plt.close(fig)

        if metadata_path.exists():
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)

            shapes = metadata.get("shapes", {})
            shape_rows = [
                {
                    "artifact": name,
                    "shape": "x".join(str(v) for v in shape),
                }
                for name, shape in shapes.items()
            ]
            pd.DataFrame(shape_rows).to_csv(
                output_dir / "sequence_shapes.csv",
                index=False,
            )

        logger.info(f"Saved sequence visualizations: {output_dir}")

    def plot_training_histories(self):
        base = Path("artifacts") / "training"

        if not base.exists():
            logger.warning("No training history artifacts found")
            return

        output_dir = self.report_dir / "training"
        output_dir.mkdir(parents=True, exist_ok=True)

        histories = []

        for history_path in base.glob("*/history.csv"):
            model_name = history_path.parent.name
            df = pd.read_csv(history_path)
            df["model"] = model_name
            histories.append(df)

        if not histories:
            return

        combined = pd.concat(histories, ignore_index=True)

        fig, ax = plt.subplots(figsize=(14, 7))
        sns.lineplot(data=combined, x="epoch", y="val_loss", hue="model", ax=ax)
        ax.set_title("Validation Loss by Model")
        fig.tight_layout()
        fig.savefig(output_dir / "validation_loss_by_model.png", dpi=200)
        plt.close(fig)

        combined.to_csv(output_dir / "training_history_combined.csv", index=False)
        logger.info(f"Saved training visualizations: {output_dir}")

    def plot_evaluation_metrics(self):
        eval_base = Path("artifacts") / "evaluation"

        if not eval_base.exists():
            logger.warning("No evaluation artifacts found")
            return

        rows = []

        for metrics_path in eval_base.glob("*/validation/metrics.json"):
            with open(metrics_path, "r", encoding="utf-8") as f:
                metrics = json.load(f)

            rows.append(
                {
                    "model": metrics_path.parents[1].name,
                    "mae": metrics.get("mae"),
                    "rmse": metrics.get("rmse"),
                    "r2": metrics.get("r2"),
                    "correlation": metrics.get("correlation"),
                    "spearman_correlation": metrics.get("spearman_correlation"),
                    "volatility_direction_accuracy": metrics.get(
                        "volatility_direction_accuracy"
                    ),
                    "bias": metrics.get("bias"),
                }
            )

        if not rows:
            return

        output_dir = self.report_dir / "evaluation"
        output_dir.mkdir(parents=True, exist_ok=True)

        df = pd.DataFrame(rows)
        df.to_csv(output_dir / "evaluation_metrics_summary.csv", index=False)

        for metric in [
            "mae",
            "rmse",
            "r2",
            "correlation",
            "spearman_correlation",
            "volatility_direction_accuracy",
            "bias",
        ]:
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.barplot(data=df, x="model", y=metric, ax=ax)
            ax.set_title(f"Validation {metric}")
            ax.tick_params(axis="x", rotation=30)
            fig.tight_layout()
            fig.savefig(output_dir / f"{metric}_by_model.png", dpi=200)
            plt.close(fig)

        logger.info(f"Saved evaluation metric visualizations: {output_dir}")


if __name__ == "__main__":
    VisualizationPipeline().run()
