from src.models.transformers.transformer_model import TransformerModel
from src.training.train_single_stream import train_single_stream_model


def build_model(model_cfg):
    return TransformerModel(
        input_dim=model_cfg["input_dim"],
        d_model=model_cfg["d_model"],
        nhead=model_cfg["nhead"],
        num_layers=model_cfg["num_layers"],
        dropout=model_cfg["dropout"],
        output_dim=model_cfg.get("output_dim", 1),
    )


def main():
    train_single_stream_model(
        model_name="transformer",
        config_path="src/models/transformer.yaml",
        model_factory=build_model,
    )


if __name__ == "__main__":
    main()
