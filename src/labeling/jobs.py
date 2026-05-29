from typing import Optional

from src.labeling.delayed_labeler import DelayedLabeler


def run_delayed_labeling(limit: int = 100, provider_name: Optional[str] = None):
    return DelayedLabeler(provider_name=provider_name).run(limit=limit)
