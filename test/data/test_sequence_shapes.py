import numpy as np


def test_sequence_shapes():

    x_5m = np.load("data/sequences/x_5m.npy", mmap_mode="r")
    x_15m = np.load("data/sequences/x_15m.npy", mmap_mode="r")
    x_1h = np.load("data/sequences/x_1h.npy", mmap_mode="r")
    y = np.load("data/sequences/y.npy", mmap_mode="r")

    assert x_5m.shape[0] == y.shape[0]
    assert x_15m.shape[0] == y.shape[0]
    assert x_1h.shape[0] == y.shape[0]
