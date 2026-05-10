"""Voting-based feature selection strategies."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import RFECV, SelectKBest, f_classif, f_regression
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.utils.validation import check_is_fitted

LOGGER = logging.getLogger(__name__)


class AutoFeatureSelector(BaseEstimator, TransformerMixin):
    """Combine multiple feature selection strategies with a simple vote.

    Each enabled strategy returns a boolean mask. A feature is selected only
    when its vote count is at least ``vote_threshold``.
    """

    def __init__(
        self,
        task: str = "classification",
        strategies: Sequence[str] | None = None,
        vote_threshold: int = 2,
        random_state: int = 42,
        cv: int = 3,
        k_best_fraction: float = 0.5,
    ):
        self.task = task
        self.strategies = strategies
        self.vote_threshold = vote_threshold
        self.random_state = random_state
        self.cv = cv
        self.k_best_fraction = k_best_fraction

    def fit(self, X, y, feature_names: Sequence[str] | None = None):
        X_array = self._to_numpy(X)
        y_array = np.asarray(y)
        n_features = X_array.shape[1]
        self.feature_names_ = self._resolve_feature_names(X, feature_names, n_features)
        self.strategies_ = [strategy.lower() for strategy in (self.strategies or ["kbest", "rfecv", "shap"])]
        self.strategy_masks_: dict[str, np.ndarray] = {}

        for strategy in self.strategies_:
            try:
                mask = self._run_strategy(strategy, X_array, y_array)
            except (ImportError, ValueError, RuntimeError, AttributeError) as exc:
                LOGGER.warning("Feature selection strategy '%s' failed and was skipped: %s", strategy, exc)
                mask = np.zeros(n_features, dtype=bool)
            self.strategy_masks_[strategy] = self._validate_mask(mask, n_features, strategy)

        self.vote_counts_, self.support_mask_ = self._apply_votes(
            self.strategy_masks_,
            vote_threshold=self.vote_threshold,
            n_features=n_features,
        )
        self.selected_features_ = np.asarray(self.feature_names_, dtype=object)[self.support_mask_]
        return self

    def transform(self, X):
        check_is_fitted(self, "support_mask_")
        X_array = self._to_numpy(X)
        if X_array.shape[1] != len(self.support_mask_):
            raise ValueError(
                f"Expected {len(self.support_mask_)} features, got {X_array.shape[1]}."
            )
        return X_array[:, self.support_mask_]

    def fit_transform(self, X, y=None, **fit_params):
        feature_names = fit_params.pop("feature_names", None)
        return self.fit(X, y, feature_names=feature_names).transform(X)

    def get_support(self) -> np.ndarray:
        check_is_fitted(self, "support_mask_")
        return self.support_mask_.copy()

    def report(self) -> pd.DataFrame:
        """Return a tidy feature-vote report for dashboards and notebooks."""

        check_is_fitted(self, "support_mask_")
        report = pd.DataFrame(
            {
                "feature_name": self.feature_names_,
                "vote_count": self.vote_counts_,
                "selected": self.support_mask_,
            }
        )
        for strategy, mask in self.strategy_masks_.items():
            report[strategy] = mask

        strategy_columns = list(self.strategy_masks_.keys())
        return report[["feature_name", "vote_count", *strategy_columns, "selected"]]

    def _run_strategy(self, strategy: str, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        if strategy == "kbest":
            return self._select_kbest(X, y)
        if strategy == "rfecv":
            return self._select_rfecv(X, y)
        if strategy == "boruta":
            return self._select_boruta(X, y)
        if strategy == "shap":
            return self._select_shap(X, y)
        raise ValueError(f"Unknown feature selection strategy: {strategy}")

    def _select_kbest(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        score_func = f_classif if self.task == "classification" else f_regression
        k = max(1, min(X.shape[1], int(np.ceil(X.shape[1] * self.k_best_fraction))))
        selector = SelectKBest(score_func=score_func, k=k)
        selector.fit(X, y)
        return selector.get_support()

    def _select_rfecv(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        estimator = self._random_forest_estimator()
        cv = self._cv_splitter(y)
        scoring = self._default_scoring(y)
        selector = RFECV(
            estimator=estimator,
            step=max(1, X.shape[1] // 20),
            cv=cv,
            scoring=scoring,
            min_features_to_select=1,
            n_jobs=1,
        )
        selector.fit(X, y)
        return selector.get_support()

    def _select_boruta(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        if X.shape[1] > 150:
            LOGGER.warning("Skipping Boruta because n_features=%s exceeds 150.", X.shape[1])
            return np.zeros(X.shape[1], dtype=bool)

        from boruta import BorutaPy

        estimator = self._random_forest_estimator(n_estimators=200, n_jobs=-1)
        selector = BorutaPy(
            estimator=estimator,
            n_estimators="auto",
            random_state=self.random_state,
            verbose=0,
            max_iter=50,
        )
        selector.fit(X, y)
        return np.asarray(selector.support_, dtype=bool)

    def _select_shap(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        import shap

        model = self._random_forest_estimator(n_estimators=200, n_jobs=-1)
        model.fit(X, y)
        sample_size = min(500, X.shape[0])
        rng = np.random.default_rng(self.random_state)
        sample_indices = rng.choice(X.shape[0], size=sample_size, replace=False)
        X_sample = X[sample_indices]

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        mean_abs = self._mean_abs_shap(shap_values)
        threshold = np.percentile(mean_abs, 30)
        return mean_abs >= threshold

    def _random_forest_estimator(self, n_estimators: int = 100, n_jobs: int = 1):
        if self.task == "classification":
            return RandomForestClassifier(
                n_estimators=n_estimators,
                random_state=self.random_state,
                class_weight="balanced",
                n_jobs=n_jobs,
            )
        return RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=self.random_state,
            n_jobs=n_jobs,
        )

    def _cv_splitter(self, y: np.ndarray):
        if self.task == "classification":
            _, class_counts = np.unique(y, return_counts=True)
            n_splits = max(2, min(self.cv, int(class_counts.min())))
            return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        n_splits = max(2, min(self.cv, len(y)))
        return KFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)

    def _default_scoring(self, y: np.ndarray) -> str:
        if self.task == "classification":
            return "roc_auc" if len(np.unique(y)) == 2 else "f1_macro"
        return "neg_root_mean_squared_error"

    def _mean_abs_shap(self, shap_values) -> np.ndarray:
        if isinstance(shap_values, list):
            class_importances = [np.abs(values).mean(axis=0) for values in shap_values]
            return np.mean(class_importances, axis=0)

        values = np.asarray(shap_values)
        if values.ndim == 3:
            return np.abs(values).mean(axis=(0, 2))
        if values.ndim == 2:
            return np.abs(values).mean(axis=0)
        raise ValueError(f"Unsupported SHAP value shape: {values.shape}")

    def _apply_votes(
        self,
        strategy_masks: dict[str, np.ndarray],
        vote_threshold: int,
        n_features: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        if strategy_masks:
            stacked_masks = np.vstack([np.asarray(mask, dtype=bool) for mask in strategy_masks.values()])
            vote_counts = stacked_masks.sum(axis=0)
        else:
            vote_counts = np.zeros(n_features, dtype=int)
        return vote_counts, vote_counts >= vote_threshold

    def _validate_mask(self, mask: np.ndarray, n_features: int, strategy: str) -> np.ndarray:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (n_features,):
            raise ValueError(
                f"Strategy '{strategy}' returned mask shape {mask.shape}; expected {(n_features,)}."
            )
        return mask

    def _resolve_feature_names(self, X, feature_names: Sequence[str] | None, n_features: int) -> list[str]:
        if feature_names is not None:
            names = list(feature_names)
        elif isinstance(X, pd.DataFrame):
            names = list(X.columns)
        else:
            names = [f"feature_{index}" for index in range(n_features)]

        if len(names) != n_features:
            raise ValueError(f"Expected {n_features} feature names, got {len(names)}.")
        return names

    def _to_numpy(self, X) -> np.ndarray:
        if isinstance(X, (pd.DataFrame, pd.Series)):
            return X.to_numpy()
        return np.asarray(X)
