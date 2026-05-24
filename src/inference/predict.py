import torch
import numpy as np
import joblib

from src.models.deep_learning.multibranch_lstm import MultiBranchLSTM


def load_model(model_path, device):
    model = MultiBranchLSTM()
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def load_scaler(path):
    return joblib.load(path)


def predict_sequence(model, scaler, sequence: np.ndarray, device):

    orig_shape = sequence.shape
    flat = sequence.reshape(-1, orig_shape[-1])

    scaled = scaler.transform(flat).reshape(orig_shape)

    x = torch.tensor(scaled, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(x)

    return out.cpu().numpy()[0]