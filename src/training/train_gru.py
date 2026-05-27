from src.models.deep_learning.gru_model import GRUModel
from src.training.train_single_stream import train_single_stream_model


def build_model(model_cfg):
    return GRUModel(
        input_dim=model_cfg["input_dim"],
        hidden_dim=model_cfg["hidden_dim"],
        num_layers=model_cfg["num_layers"],
        dropout=model_cfg["dropout"],
        output_dim=model_cfg.get("output_dim", 1),
    )


def main():
    train_single_stream_model(
        model_name="gru",
        config_path="src/models/gru.yaml",
        model_factory=build_model,
    )


if __name__ == "__main__":
    main()
