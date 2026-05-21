from pathlib import Pat
import joblib
import numpy as np
import pandas as pd
import torch

from src.models.deep_learning.lstm_model import LSTMModel


class RollingForecaster:
    def __init__(
        self,
        model,
        scaler,
        device,
    ):
        self.model = model.to(device)
        self.scaler = scaler
        self.device = device

    @torch.no_grad()
    def predict(self, sequence):
        self.model.eval()

        scaled = self.scaler.transform(sequence)

        tensor = torch.tensor(
            scaled,
            dtype=torch.float32,
        ).unsqueeze(0).to(self.device)

        prediction = self.model(tensor)

        return prediction.cpu().numpy()[0][0]