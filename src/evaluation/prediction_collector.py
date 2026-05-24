import numpy as np
import torch


def normalize_model_output(outputs):
    """
    Normalize model outputs across:
    - (B,)
    - (B,1)
    - (B,T,1)
    - tuple outputs
    """

    # LSTM-style tuple output
    if isinstance(outputs, tuple):
        outputs = outputs[0]

    # sequence output
    if outputs.ndim == 3:
        outputs = outputs[:, -1, :]

    # (B,1) -> (B,)
    if outputs.ndim == 2 and outputs.shape[-1] == 1:
        outputs = outputs.squeeze(-1)

    return outputs


@torch.no_grad()
def collect_predictions(
    model,
    loader,
    device="cpu",
):

    model.eval()

    predictions = []
    targets = []

    for batch in loader:

        # ---------------------------------------------
        # canonical target handling
        # ---------------------------------------------
        if "target" in batch:
            y = batch["target"].to(device)

        elif "y" in batch:
            y = batch["y"].to(device)

        else:
            raise KeyError(
                f"No target found in batch keys: {batch.keys()}"
            )

        # ---------------------------------------------
        # MULTI-TIMEFRAME INPUT
        # ---------------------------------------------
        is_multi_input = all(
            k in batch
            for k in ["x_5m", "x_15m", "x_1h"]
        )

        if is_multi_input:

            x_5m = batch["x_5m"].to(device)
            x_15m = batch["x_15m"].to(device)
            x_1h = batch["x_1h"].to(device)

            outputs = model(
                x_5m,
                x_15m,
                x_1h,
            )

        # ---------------------------------------------
        # SINGLE STREAM INPUT
        # ---------------------------------------------
        else:

            if "x" in batch:
                x = batch["x"].to(device)

            elif "x_5m" in batch:
                x = batch["x_5m"].to(device)

            else:
                raise KeyError(
                    f"No valid input found in batch keys: {batch.keys()}"
                )

            outputs = model(x)

        # ---------------------------------------------
        # normalize outputs
        # ---------------------------------------------
        outputs = normalize_model_output(outputs)

        predictions.append(
            outputs.detach().cpu().numpy()
        )

        targets.append(
            y.detach().cpu().numpy()
        )

    predictions = np.concatenate(predictions).reshape(-1)
    targets = np.concatenate(targets).reshape(-1)

    return {
        "predictions": predictions,
        "targets": targets,
    }