"""Automatic preprocessing for tabular AutoML experiments."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.utils.validation import check_is_fitted


class AutoPreprocessor(BaseEstimator, TransformerMixin):
    """Detect column types and build a leakage-safe preprocessing pipeline.

    Numeric columns are median-imputed and robust-scaled. Object/category/bool
    columns are mode-imputed and one-hot encoded. Low-cardinality numeric
    columns are treated as categorical because IDs, flags, and rating-like
    values often behave better that way in portfolio datasets.
    """

    def __init__(self, categorical_threshold: int = 20):
        self.categorical_threshold = categorical_threshold

    def fit(self, X, y=None):
        """Learn preprocessing statistics from the training data only."""

        X_df = self._to_dataframe(X)
        self.input_features_ = list(X_df.columns)
        self.numeric_features_, self.categorical_features_ = self._detect_columns(X_df)

        transformers = []
        if self.numeric_features_:
            numeric_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", RobustScaler()),
                ]
            )
            transformers.append(("numeric", numeric_pipeline, self.numeric_features_))

        if self.categorical_features_:
            categorical_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    (
                        "encoder",
                        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    ),
                ]
            )
            transformers.append(("categorical", categorical_pipeline, self.categorical_features_))

        self.transformer_ = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=False,
        )
        self.transformer_.fit(X_df, y)
        self.feature_names_out_ = np.asarray(self.transformer_.get_feature_names_out(), dtype=object)
        return self

    def transform(self, X):
        """Transform data using statistics learned during ``fit``."""

        check_is_fitted(self, "transformer_")
        X_df = self._to_dataframe(X, columns=self.input_features_)
        transformed = self.transformer_.transform(X_df)
        return np.asarray(transformed, dtype=float)

    def fit_transform(self, X, y=None, **fit_params):
        """Fit then transform, matching scikit-learn's transformer contract."""

        return self.fit(X, y).transform(X)

    def get_feature_names_out(self, input_features: Iterable[str] | None = None):
        """Return output feature names after scaling and one-hot encoding."""

        check_is_fitted(self, "feature_names_out_")
        return self.feature_names_out_

    def _detect_columns(self, X: pd.DataFrame) -> tuple[list[str], list[str]]:
        numeric_features: list[str] = []
        categorical_features: list[str] = []

        for column in X.columns:
            series = X[column]
            if pd.api.types.is_numeric_dtype(series) and series.nunique(dropna=True) > self.categorical_threshold:
                numeric_features.append(column)
            else:
                categorical_features.append(column)

        return numeric_features, categorical_features

    def _to_dataframe(self, X, columns: list[str] | None = None) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            X_df = X.copy()
        elif isinstance(X, pd.Series):
            X_df = X.to_frame()
        else:
            X_df = pd.DataFrame(X, columns=columns)

        X_df = X_df.replace({None: np.nan})
        if columns is not None:
            missing_columns = [column for column in columns if column not in X_df.columns]
            if missing_columns:
                raise ValueError(f"Input is missing columns seen during fit: {missing_columns}")
            X_df = X_df[columns]

        return X_df
