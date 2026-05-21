import torch


def test_sequence_shapes():
    data = torch.load(
        "data/sequences/train_dataset.pt"
    )

    assert data["x_5m"].shape[0] > 0
    assert data["targets"].shape[0] > 0