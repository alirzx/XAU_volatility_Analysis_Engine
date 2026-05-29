from pathlib import Path

from src.model_registry.registry import ProductionModelRegistry


def test_production_registry_loads_champion_contract():
    registry = ProductionModelRegistry(Path("artifacts/model_registry/registry.json"))
    document = registry.load()

    assert document.champion == "bidirectional_multibranch_lstm"
    assert document.candidate in document.models
    assert document.models[document.candidate].status == "candidate"
    assert document.models[document.champion].status == "champion"
    assert document.models[document.champion].feature_count == 19
    assert document.models[document.champion].horizon_minutes == 240


def test_production_registry_champion_model_contract():
    registry = ProductionModelRegistry(Path("artifacts/model_registry/registry.json"))
    champion = registry.champion()

    assert champion.model_type == "multi"
    assert champion.master_timeframe == "5m"
    assert champion.target == "log_relative_future_realized_volatility"
