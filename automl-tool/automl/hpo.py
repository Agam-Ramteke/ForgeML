"""Optuna-powered hyperparameter optimization."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from uuid import uuid4

import numpy as np
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score

try:
    import mlflow
except ImportError:  # pragma: no cover - exercised only in minimal environments
    mlflow = None

LOGGER = logging.getLogger(__name__)


class HPOEngine:
    """Optimize every model in a model zoo using Optuna."""

    def __init__(
        self,
        task: str = "classification",
        n_trials: int = 50,
        cv: int = 5,
        metric: str | None = None,
        random_state: int = 42,
        experiment_name: str = "AutoML_Experiment",
    ):
        self.task = task
        self.n_trials = n_trials
        self.cv = cv
        self.metric = metric or ("roc_auc" if task == "classification" else "neg_root_mean_squared_error")
        self.random_state = random_state
        self.experiment_name = experiment_name

    def optimize_all(self, model_zoo: dict, X, y) -> list[dict]:
        """Optimize each model and return results sorted by best score."""

        if mlflow is not None:
            mlflow.set_experiment(self.experiment_name)

        results = []
        for index, (model_name, model_spec) in enumerate(model_zoo.items(), start=1):
            print(f"[{index}/{len(model_zoo)}] Optimizing {model_name}...")
            try:
                result = self.optimize_model(model_name, model_spec, X, y)
            except (ValueError, RuntimeError, TypeError) as exc:
                LOGGER.warning("Skipping model '%s' after optimization failure: %s", model_name, exc)
                continue
            results.append(result)

        return sorted(results, key=lambda item: item["best_score"], reverse=True)

    def optimize_model(self, model_name: str, model_spec: dict, X, y) -> dict:
        X_array = np.asarray(X)
        y_array = np.asarray(y)
        study_name = f"{model_name}_{uuid4().hex[:8]}"
        study = optuna.create_study(
            direction="maximize",
            study_name=study_name,
            sampler=TPESampler(seed=self.random_state),
            pruner=MedianPruner(n_warmup_steps=5),
        )

        with self._mlflow_nested_run(model_name):
            study.optimize(
                lambda trial: self._objective(trial, model_spec, X_array, y_array),
                n_trials=self.n_trials,
                show_progress_bar=False,
            )
            completed_trials = [
                trial
                for trial in study.trials
                if trial.state == optuna.trial.TrialState.COMPLETE and trial.value is not None
            ]
            if not completed_trials:
                raise RuntimeError(f"No successful trials completed for {model_name}.")

            best_params = dict(study.best_params)
            best_score = float(study.best_value)
            if mlflow is not None:
                mlflow.log_params({f"best_{key}": value for key, value in best_params.items()})
                mlflow.log_metric("best_score", best_score)
                mlflow.log_param("metric", self.metric)
                mlflow.log_param("study_name", study_name)

        return {
            "model_name": model_name,
            "best_score": best_score,
            "best_params": best_params,
            "fixed_params": dict(model_spec.get("fixed_params", {})),
            "model_class": model_spec["class"],
            "metric": self.metric,
            "study": study,
            "study_name": study_name,
        }

    def _objective(self, trial, model_spec: dict, X: np.ndarray, y: np.ndarray) -> float:
        try:
            params = {
                **model_spec.get("fixed_params", {}),
                **model_spec["search_space"](trial),
            }
            estimator = model_spec["class"](**params)
            scores = cross_val_score(
                estimator,
                X,
                y,
                cv=self._cv_splitter(y),
                scoring=self.metric,
                n_jobs=1,
                error_score="raise",
            )
            for step, score in enumerate(scores):
                trial.report(float(score), step=step)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            return float(np.mean(scores))
        except optuna.TrialPruned:
            raise
        except (ValueError, RuntimeError, TypeError, FloatingPointError) as exc:
            LOGGER.warning("Trial %s failed and will be assigned a poor score: %s", trial.number, exc)
            return -1e12

    def _cv_splitter(self, y: np.ndarray):
        if self.task == "classification":
            _, class_counts = np.unique(y, return_counts=True)
            n_splits = max(2, min(self.cv, int(class_counts.min())))
            return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        n_splits = max(2, min(self.cv, len(y)))
        return KFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)

    def _mlflow_nested_run(self, model_name: str):
        if mlflow is None:
            return nullcontext()
        return mlflow.start_run(run_name=model_name, nested=True)
