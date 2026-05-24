from src.pipelines.build_feature_pipeline import FeaturePipeline


def test_pipeline_initialization():
    pipeline = FeaturePipeline()

    assert pipeline is not None
    assert hasattr(pipeline, "process_timeframe")