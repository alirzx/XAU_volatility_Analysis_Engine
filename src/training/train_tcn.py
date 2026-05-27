from src.models.deep_learning.tcn_model import TCNModel
from src.training.train_single_stream import train_single_stream_model


def build_model(model_cfg):
    return TCNModel(
        input_dim=model_cfg["input_dim"],
        channels=model_cfg["channels"],
        kernel_size=model_cfg["kernel_size"],
        dropout=model_cfg["dropout"],
        output_dim=model_cfg.get("output_dim", 1),
    )


def main():
    train_single_stream_model(
        model_name="tcn",
        config_path="src/models/tcn.yaml",
        model_factory=build_model,
    )


if __name__ == "__main__":
    main()
