import pytest

pytest.importorskip("optuna")
pytest.importorskip("sklearn")

from sklearn.datasets import make_classification

from automl.hpo import HPOEngine
from automl.model_zoo import get_model_zoo


def test_hpo_single_model_returns_best_params_and_score():
    X, y = make_classification(
        n_samples=90,
        n_features=8,
        n_informative=5,
        n_redundant=0,
        random_state=42,
    )
    model_zoo = get_model_zoo("classification", filter_list=["LogisticRegression"])
    engine = HPOEngine(task="classification", n_trials=3, cv=3, metric="roc_auc", random_state=42)

    results = engine.optimize_all(model_zoo, X, y)

    assert len(results) == 1
    assert isinstance(results[0]["best_params"], dict)
    assert isinstance(results[0]["best_score"], float)
