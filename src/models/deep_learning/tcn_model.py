import torch
import torch.nn as nn


class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout):
        super().__init__()

        padding = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
        )

        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
        )

        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.downsample = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else None
        )

    def forward(self, x):

        out = self.conv1(x)
        out = self.relu1(out)
        out = self.dropout1(out)

        out = self.conv2(out)
        out = self.relu2(out)
        out = self.dropout2(out)

        residual = x if self.downsample is None else self.downsample(x)

        min_len = min(out.shape[-1], residual.shape[-1])

        out = out[:, :, :min_len]
        residual = residual[:, :, :min_len]

        return out + residual


class TCNModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        channels: list,
        kernel_size: int,
        dropout: float,
        output_dim: int = 1,
    ):
        super().__init__()

        layers = []

        for i, out_channels in enumerate(channels):
            in_channels = input_dim if i == 0 else channels[i - 1]

            layers.append(
                TemporalBlock(
                    in_channels,
                    out_channels,
                    kernel_size,
                    dilation=2 ** i,
                    dropout=dropout,
                )
            )

        self.network = nn.Sequential(*layers)

        self.head = nn.Linear(channels[-1], output_dim)

    def forward(self, x):

        x = x.transpose(1, 2)  # (B,T,F) -> (B,F,T)

        x = self.network(x)

        # FIX: global average pooling (critical for volatility forecasting)
        x = torch.mean(x, dim=-1)

        return self.head(x).squeeze(-1)