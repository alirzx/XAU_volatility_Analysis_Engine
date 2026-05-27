import torch
import torch.nn as nn


class BidirectionalEncoder(nn.Module):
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
            bidirectional=True,
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        h_forward = h[-2]
        h_backward = h[-1]
        h = torch.cat([h_forward, h_backward], dim=1)
        return self.dropout(h)


class BidirectionalMultiBranchLSTM(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        fusion_dim: int,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.encoder_5m = BidirectionalEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.encoder_15m = BidirectionalEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.encoder_1h = BidirectionalEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

        encoded_dim = hidden_dim * 2

        self.fusion = nn.Sequential(
            nn.Linear(encoded_dim * 3, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim // 2, 1),
        )

    def forward(self, x_5m, x_15m, x_1h):
        h = torch.cat(
            [
                self.encoder_5m(x_5m),
                self.encoder_15m(x_15m),
                self.encoder_1h(x_1h),
            ],
            dim=1,
        )

        return self.fusion(h).squeeze(-1)
