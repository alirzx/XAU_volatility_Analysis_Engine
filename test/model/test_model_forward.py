import torch
from src.models.deep_learning.multibranch_lstm import MultiBranchLSTM


def test_model_forward():

    model = MultiBranchLSTM()

    batch_size = 4
    seq_len = 16
    features = 21

    x_5m = torch.randn(batch_size, seq_len, features)
    x_15m = torch.randn(batch_size, seq_len, features)
    x_1h = torch.randn(batch_size, seq_len, features)

    out = model(x_5m, x_15m, x_1h)

    assert out.shape[0] == batch_size