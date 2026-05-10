import pytest

pytest.importorskip("openml")
pytest.importorskip("sklearn")
pytest.importorskip("optuna")

import openml

from automl.pipeline import AutoMLPipeline


def test_pipeline_credit_g_integration():
    dataset = openml.datasets.get_dataset(31)
    X, y, _, _ = dataset.get_data(
        dataset_format="dataframe",
        target=dataset.default_target_attribute,
    )
    pipeline = AutoMLPipeline(
        task="classification",
        test_size=0.2,
        n_trials=5,
        cv=3,
        vote_threshold=1,
        feature_strategies=["kbest"],
        metric="roc_auc",
        models=["RandomForest", "ExtraTrees", "LogisticRegression"],
        experiment_name="AutoML_Test",
        random_state=42,
    )

    pipeline.fit(X, y)
    leaderboard = pipeline.leaderboard()

    assert not leaderboard.empty
    assert leaderboard["best_score"].max() > 0.72
