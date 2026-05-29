from typing import Any, Dict


def load_reference_stats() -> Dict[str, Any]:
    return {
        "status": "not_configured",
        "message": (
            "Training reference feature statistics are not yet persisted. "
            "Prediction and residual monitoring are active; feature drift will "
            "become strict after reference stats are exported from training."
        ),
    }
