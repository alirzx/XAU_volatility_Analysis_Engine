import torch
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.models.deep_learning.multibranch_lstm import MultiBranchLSTM
from src.training.datasets.multi_timeframe_dataset import MultiTimeframeDataset


def evaluate(model, loader):

    preds = []
    targets = []

    model.eval()

    with torch.no_grad():

        for batch in loader:

            out = model(
                batch["x_5m"],
                batch["x_15m"],
                batch["x_1h"],
            )

            preds.append(out.numpy())
            targets.append(batch["y"].numpy())

    preds = np.concatenate(preds)
    targets = np.concatenate(targets)

    print("MAE:", mean_absolute_error(targets, preds))
    print("RMSE:", mean_squared_error(targets, preds) ** 0.5)