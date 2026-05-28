from pathlib import Path

import pytest

from src.api.config import settings
from src.api.services.model_loader import get_model_service


def test_default_model_bundle_loads():
    bundle_dir = Path(settings.artifact_root) / settings.default_model
    if not bundle_dir.exists():
        pytest.skip(f"Default model bundle not found: {bundle_dir}")

    get_model_service.cache_clear()
    service = get_model_service(settings.default_model)

    assert service.model_name == settings.default_model
    assert service.model is not None
    assert service.scaler is not None
    assert len(service.feature_columns) == 19
    assert service.model_hash
