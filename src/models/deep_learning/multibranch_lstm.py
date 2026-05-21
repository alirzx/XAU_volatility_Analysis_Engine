import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            batch_first=True,
        )

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return h[-1]


class MultiBranchLSTM(nn.Module):

    def __init__(
        self,
        input_dim: int = 21,
        hidden_dim: int = 64,
        fusion_dim: int = 128,
    ):
        super().__init__()

        self.encoder_5m = Encoder(input_dim, hidden_dim)
        self.encoder_15m = Encoder(input_dim, hidden_dim)
        self.encoder_1h = Encoder(input_dim, hidden_dim)

        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(fusion_dim, 1),
        )

    def forward(self, x_5m, x_15m, x_1h):

        h1 = self.encoder_5m(x_5m)
        h2 = self.encoder_15m(x_15m)
        h3 = self.encoder_1h(x_1h)

        h = torch.cat([h1, h2, h3], dim=1)

        return self.fusion(h).squeeze(-1)