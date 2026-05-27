import numpy as np


def log_relative_to_ratio(value):
    return np.exp(value)


def log_relative_to_percent_change(value):
    return (np.exp(value) - 1.0) * 100.0


def transform_log_relative_value(value):
    ratio = float(log_relative_to_ratio(value))
    percent_change = float(log_relative_to_percent_change(value))

    return {
        "raw_log_relative": float(value),
        "volatility_ratio": ratio,
        "volatility_change_pct": percent_change,
        "interpretation": (
            "future volatility expansion"
            if percent_change > 0
            else "future volatility contraction"
        ),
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
