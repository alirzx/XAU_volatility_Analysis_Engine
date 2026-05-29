import numpy as np


DEFAULT_REGIME_NEUTRAL_THRESHOLD_PCT = 0.0


def log_relative_to_ratio(value):
    return np.exp(value)


def log_relative_to_percent_change(value):
    return (np.exp(value) - 1.0) * 100.0


def classify_volatility_regime(
    value,
    neutral_threshold_pct=DEFAULT_REGIME_NEUTRAL_THRESHOLD_PCT,
):
    percent_change = float(log_relative_to_percent_change(value))
    threshold = abs(float(neutral_threshold_pct))

    if percent_change > threshold:
        return "expansion"

    if percent_change < -threshold:
        return "contraction"

    return "neutral"


def transform_log_relative_value(
    value,
    neutral_threshold_pct=DEFAULT_REGIME_NEUTRAL_THRESHOLD_PCT,
):
    ratio = float(log_relative_to_ratio(value))
    percent_change = float(log_relative_to_percent_change(value))
    regime = classify_volatility_regime(value, neutral_threshold_pct)

    return {
        "raw_log_relative": float(value),
        "volatility_ratio": ratio,
        "volatility_change_pct": percent_change,
        "volatility_regime": regime,
        "regime_neutral_threshold_pct": abs(float(neutral_threshold_pct)),
        "interpretation": f"future volatility {regime}",
    }


def transform_log_relative_array(values):
    values = np.asarray(values)
    ratio = log_relative_to_ratio(values)
    percent_change = log_relative_to_percent_change(values)

    return {
        "raw_log_relative": values,
        "volatility_ratio": ratio,
        "volatility_change_pct": percent_change,
    }
