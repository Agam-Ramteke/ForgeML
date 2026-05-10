import numpy as np
import pytest

pytest.importorskip("sklearn")

from sklearn.datasets import make_classification

from automl.feature_selection import AutoFeatureSelector


def test_vote_threshold_logic():
    selector = AutoFeatureSelector(vote_threshold=2)
    masks = {
        "kbest": np.array([True, True, False, False]),
        "rfecv": np.array([True, False, True, False]),
        "shap": np.array([False, True, True, False]),
    }

    vote_counts, selected = selector._apply_votes(masks, vote_threshold=2, n_features=4)

    assert vote_counts.tolist() == [2, 2, 2, 0]
    assert selected.tolist() == [True, True, True, False]


def test_selected_features_populated_with_kbest():
    X, y = make_classification(
        n_samples=80,
        n_features=8,
        n_informative=4,
        n_redundant=0,
        random_state=42,
    )
    selector = AutoFeatureSelector(strategies=["kbest"], vote_threshold=1, random_state=42)

    transformed = selector.fit_transform(X, y)

    assert transformed.shape[1] == len(selector.selected_features_)
    assert len(selector.selected_features_) > 0


def test_report_columns_are_complete():
    X, y = make_classification(
        n_samples=80,
        n_features=6,
        n_informative=3,
        n_redundant=0,
        random_state=42,
    )
    selector = AutoFeatureSelector(strategies=["kbest"], vote_threshold=1, random_state=42)
    selector.fit(X, y, feature_names=[f"col_{index}" for index in range(X.shape[1])])

    report = selector.report()

    assert {"feature_name", "vote_count", "kbest", "selected"}.issubset(report.columns)
    assert report["selected"].dtype == bool
