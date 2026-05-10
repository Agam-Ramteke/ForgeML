import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from automl.preprocessor import AutoPreprocessor


def test_numeric_only_has_no_nan_and_correct_shape():
    X = pd.DataFrame(
        {
            "age": [21, 35, np.nan, 42, 58, 63, 70, 81, 29, 44, 51, 62, 73, 84, 95, 33, 47, 59, 61, 72, 83, 34, 46, 57, 68],
            "income": [50_000, 64_000, 52_000, np.nan, 88_000, 92_000, 99_000, 105_000, 56_000, 75_000, 80_000, 91_000, 103_000, 112_000, 130_000, 67_000, 74_000, 86_000, 95_000, 110_000, 125_000, 69_000, 77_000, 89_000, 101_000],
        }
    )

    transformed = AutoPreprocessor().fit_transform(X)

    assert transformed.shape == (25, 2)
    assert not np.isnan(transformed).any()


def test_categorical_only_has_no_nan_and_expands_columns():
    X = pd.DataFrame(
        {
            "city": ["Delhi", "Mumbai", None, "Delhi"],
            "segment": ["A", "B", "A", None],
        }
    )

    preprocessor = AutoPreprocessor()
    transformed = preprocessor.fit_transform(X)

    assert transformed.shape == (4, 4)
    assert not np.isnan(transformed).any()
    assert set(preprocessor.get_feature_names_out()) == {"city_Delhi", "city_Mumbai", "segment_A", "segment_B"}


def test_mixed_data_treats_low_cardinality_numeric_as_categorical():
    X = pd.DataFrame(
        {
            "tenure": [1, 2, 3, np.nan, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
            "rating": [1, 1, 2, 2, np.nan, 3, 3, 4, 4, 5, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5],
            "state": ["CA", "NY", "CA", None, "TX", "TX", "CA", "NY", "CA", "TX", "NY", "CA", "TX", "NY", "CA", "TX", "NY", "CA", "TX", "NY", "CA"],
        }
    )

    preprocessor = AutoPreprocessor()
    transformed = preprocessor.fit_transform(X)

    assert transformed.shape[0] == 21
    assert "tenure" in preprocessor.categorical_features_
    assert "rating" in preprocessor.categorical_features_
    assert not np.isnan(transformed).any()
