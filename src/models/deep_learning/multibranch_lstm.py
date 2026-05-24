import torch
import torch.nn as nn


class Encoder(nn.Module):

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        _, (h, _) = self.lstm(x)

        h = h[-1]

        return self.dropout(h)


class MultiBranchLSTM(nn.Module):

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        fusion_dim: int,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.encoder_5m = Encoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

        self.encoder_15m = Encoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

        self.encoder_1h = Encoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(fusion_dim // 2, 1),
        )

    def forward(self, x_5m, x_15m, x_1h):

        h_5m = self.encoder_5m(x_5m)

        h_15m = self.encoder_15m(x_15m)

        h_1h = self.encoder_1h(x_1h)

        h = torch.cat(
            [
                h_5m,
                h_15m,
                h_1h,
            ],
            dim=1,
        )

        out = self.fusion(h)

        return out.squeeze(-1)