"""Model registry and Optuna search spaces."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from importlib import import_module
from typing import Any

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge

LOGGER = logging.getLogger(__name__)


def get_model_zoo(task: str, filter_list: Iterable[str] | None = None) -> dict[str, dict[str, Any]]:
    """Return model definitions for a task.

    Each entry contains the estimator class, fixed constructor parameters, and
    a search-space function that accepts an Optuna trial.
    """

    task = task.lower()
    if task not in {"classification", "regression"}:
        raise ValueError("task must be either 'classification' or 'regression'")

    selected_names = set(filter_list or [])
    registry = _classification_zoo() if task == "classification" else _regression_zoo()
    if selected_names:
        registry = {name: spec for name, spec in registry.items() if name in selected_names}

    available_registry = {}
    for name, spec in registry.items():
        if spec["class"] is None:
            LOGGER.warning("Skipping %s because its optional dependency is not installed.", name)
            continue
        available_registry[name] = spec
    return available_registry


def _classification_zoo() -> dict[str, dict[str, Any]]:
    return {
        "RandomForest": {
            "class": RandomForestClassifier,
            "fixed_params": {"random_state": 42, "n_jobs": 1, "class_weight": "balanced"},
            "search_space": _random_forest_space,
        },
        "XGBoost": {
            "class": _optional_class("xgboost", "XGBClassifier"),
            "fixed_params": {
                "random_state": 42,
                "n_jobs": 1,
                "eval_metric": "logloss",
                "tree_method": "hist",
                "verbosity": 0,
            },
            "search_space": _xgboost_space,
        },
        "LightGBM": {
            "class": _optional_class("lightgbm", "LGBMClassifier"),
            "fixed_params": {"random_state": 42, "n_jobs": 1, "verbosity": -1},
            "search_space": _lightgbm_space,
        },
        "CatBoost": {
            "class": _optional_class("catboost", "CatBoostClassifier"),
            "fixed_params": {
                "random_seed": 42,
                "verbose": False,
                "allow_writing_files": False,
            },
            "search_space": _catboost_space,
        },
        "LogisticRegression": {
            "class": LogisticRegression,
            "fixed_params": {"random_state": 42, "max_iter": 2000, "solver": "lbfgs"},
            "search_space": _logistic_regression_space,
        },
        "ExtraTrees": {
            "class": ExtraTreesClassifier,
            "fixed_params": {"random_state": 42, "n_jobs": 1, "class_weight": "balanced"},
            "search_space": _extra_trees_space,
        },
    }


def _regression_zoo() -> dict[str, dict[str, Any]]:
    return {
        "RandomForest": {
            "class": RandomForestRegressor,
            "fixed_params": {"random_state": 42, "n_jobs": 1},
            "search_space": _random_forest_space,
        },
        "XGBoost": {
            "class": _optional_class("xgboost", "XGBRegressor"),
            "fixed_params": {
                "random_state": 42,
                "n_jobs": 1,
                "tree_method": "hist",
                "verbosity": 0,
            },
            "search_space": _xgboost_space,
        },
        "LightGBM": {
            "class": _optional_class("lightgbm", "LGBMRegressor"),
            "fixed_params": {"random_state": 42, "n_jobs": 1, "verbosity": -1},
            "search_space": _lightgbm_space,
        },
        "Ridge": {
            "class": Ridge,
            "fixed_params": {},
            "search_space": _ridge_space,
        },
    }


def _optional_class(module_name: str, class_name: str):
    try:
        module = import_module(module_name)
    except ImportError:
        return None
    return getattr(module, class_name)


def _random_forest_space(trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 500),
        "max_depth": trial.suggest_int("max_depth", 3, 32),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
    }


def _extra_trees_space(trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 500),
        "max_depth": trial.suggest_int("max_depth", 3, 32),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
    }


def _xgboost_space(trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 500),
        "max_depth": trial.suggest_int("max_depth", 2, 10),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
    }


def _lightgbm_space(trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 500),
        "num_leaves": trial.suggest_int("num_leaves", 16, 256),
        "max_depth": trial.suggest_int("max_depth", 3, 16),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 0.3, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 60),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
    }


def _catboost_space(trial) -> dict[str, Any]:
    return {
        "iterations": trial.suggest_int("iterations", 50, 500),
        "depth": trial.suggest_int("depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 0.3, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-3, 10.0, log=True),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
    }


def _logistic_regression_space(trial) -> dict[str, Any]:
    return {
        "C": trial.suggest_float("C", 1e-3, 100.0, log=True),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }


def _ridge_space(trial) -> dict[str, Any]:
    return {
        "alpha": trial.suggest_float("alpha", 1e-4, 100.0, log=True),
        "fit_intercept": trial.suggest_categorical("fit_intercept", [True, False]),
        "solver": trial.suggest_categorical("solver", ["auto", "svd", "cholesky", "lsqr"]),
    }
