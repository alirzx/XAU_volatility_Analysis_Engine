import pytest

from src.evaluation.target_transforms import (
    classify_volatility_regime,
    transform_log_relative_value,
)


def test_log_relative_transform_expansion():
    transformed = transform_log_relative_value(0.10)

    assert transformed["volatility_ratio"] > 1.0
    assert transformed["volatility_change_pct"] > 0.0
    assert transformed["volatility_regime"] == "expansion"


def test_log_relative_transform_contraction():
    transformed = transform_log_relative_value(-0.10)

    assert transformed["volatility_ratio"] < 1.0
    assert transformed["volatility_change_pct"] < 0.0
    assert transformed["volatility_regime"] == "contraction"


def test_log_relative_transform_neutral_threshold():
    assert classify_volatility_regime(0.001, neutral_threshold_pct=1.0) == "neutral"
    assert classify_volatility_regime(-0.001, neutral_threshold_pct=1.0) == "neutral"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.10, "expansion"),
        (-0.10, "contraction"),
        (0.0, "neutral"),
    ],
)
def test_classify_volatility_regime(value, expected):
    assert classify_volatility_regime(value) == expected
