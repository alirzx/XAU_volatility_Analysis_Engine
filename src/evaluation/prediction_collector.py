import numpy as np
import torch
import inspect


@torch.no_grad()
def collect_predictions(
    model,
    loader,
    device="cpu",
):

    model.eval()

    predictions = []
    targets = []

    
    # Detect model forward signature (single vs multi branch)
   
    sig = inspect.signature(model.forward)
    num_params = len(sig.parameters)

    is_multi_input = num_params >= 3  # heuristic: (x_5m, x_15m, x_1h)

    for batch in loader:

        y = batch["y"].to(device)

        # -----------------------------------------------------
        # MULTI-BRANCH MODEL (TCN / multi-timeframe LSTM)
        # -----------------------------------------------------
        if is_multi_input:

            # safe key handling
            if "x_5m" not in batch:
                raise KeyError(f"Expected multi-input batch but got keys: {batch.keys()}")

            x_5m = batch["x_5m"].to(device)
            x_15m = batch["x_15m"].to(device)
            x_1h = batch["x_1h"].to(device)

            outputs = model(x_5m, x_15m, x_1h)

        # -----------------------------------------------------
        # SINGLE-BRANCH MODEL (simple TCN / LSTM / CNN)
        # -----------------------------------------------------
        else:

            # try common fallback keys
            if "x" in batch:
                x = batch["x"].to(device)
            elif "x_5m" in batch:
                x = batch["x_5m"].to(device)
            else:
                raise KeyError(f"No valid input found in batch keys: {batch.keys()}")

            outputs = model(x)

        # -----------------------------------------------------
        # collect outputs
        # -----------------------------------------------------
        predictions.append(outputs.detach().cpu().numpy())
        targets.append(y.detach().cpu().numpy())

    predictions = np.concatenate(predictions).reshape(-1)
    targets = np.concatenate(targets).reshape(-1)

    return {
        "predictions": predictions,
        "targets": targets,
    }