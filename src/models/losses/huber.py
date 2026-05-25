import torch.nn as nn

class HuberLoss(nn.Module):
    def __init__(self, delta: float = 1.0):
        super().__init__()
        self.loss_fn = nn.HuberLoss(delta=delta)

    def forward(self, preds, targets):
        return self.loss_fn(
            preds.view(-1),
            targets.view(-1)
        )