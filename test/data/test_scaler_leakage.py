import numpy as np

from src.preprocessing.scaling import LeakageSafeScaler


def test_leakage_safe_scaler_does_not_refit_after_initial_fit():
    train = np.zeros((4, 3, 2), dtype=np.float32)
    future = np.full((4, 3, 2), 1000.0, dtype=np.float32)

    scaler = LeakageSafeScaler()
    scaler.fit(train)
    center_before = scaler.scaler.center_.copy()
    scaler.fit(future)

    np.testing.assert_array_equal(center_before, scaler.scaler.center_)


def test_leakage_safe_scaler_preserves_3d_shape():
    train = np.arange(24, dtype=np.float32).reshape(4, 3, 2)
    scaler = LeakageSafeScaler()
    scaler.fit(train)

    transformed = scaler.transform(train)

    assert transformed.shape == train.shape
