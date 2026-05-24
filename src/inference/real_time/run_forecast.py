from pathlib import Path
import joblib
import numpy as np
import torch


class RollingForecaster:
    def __init__(self, model, scaler, device):
        self.model = model.to(device)
        self.scaler = scaler
        self.device = device

    @torch.no_grad()
    def predict(self, sequence: np.ndarray):

        self.model.eval()

        # (T, F) → flatten scaling safety
        orig_shape = sequence.shape
        flat = sequence.reshape(-1, orig_shape[-1])

        scaled = self.scaler.transform(flat)
        scaled = scaled.reshape(orig_shape)

        tensor = torch.tensor(
            scaled,
            dtype=torch.float32,
        ).unsqueeze(0).to(self.device)

        pred = self.model(tensor)

        return pred.detach().cpu().numpy().reshape(-1)[0]