import torch
import torch.nn as nn


class LSTMModel(nn.Module):

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        output_dim: int = 1,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

        self._init_weights()

    def _init_weights(self):

        for name, param in self.lstm.named_parameters():

            if "weight" in name:
                nn.init.xavier_uniform_(param)

            elif "bias" in name:
                nn.init.constant_(param, 0.0)

        for m in self.head:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):

        out, _ = self.lstm(x)

        last_hidden = out[:, -1, :]

        preds = self.head(last_hidden)

        return preds.squeeze(-1)