"""High-level orchestration for the AutoML workflow."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_is_fitted

from automl.evaluator import Evaluator
from automl.explainer import Explainer
from automl.feature_selection import AutoFeatureSelector
from automl.hpo import HPOEngine
from automl.model_zoo import get_model_zoo
from automl.preprocessor import AutoPreprocessor

try:
    import mlflow
except ImportError:  # pragma: no cover - exercised only in minimal environments
    mlflow = None

LOGGER = logging.getLogger(__name__)


class AutoMLPipeline:
    """Run preprocessing, feature selection, HPO, refitting, and evaluation."""

    def __init__(
        self,
        task: str = "classification",
        test_size: float = 0.2,
        n_trials: int = 50,
        cv: int = 5,
        vote_threshold: int = 2,
        feature_strategies: Sequence[str] | None = None,
        metric: str | None = None,
        experiment_name: str = "AutoML_Experiment",
        models: Sequence[str] | None = None,
        random_state: int = 42,
    ):
        self.task = task
        self.test_size = test_size
        self.n_trials = n_trials
        self.cv = cv
        self.vote_threshold = vote_threshold
        self.feature_strategies = feature_strategies
        self.metric = metric
        self.experiment_name = experiment_name
        self.models = models
        self.random_state = random_state

    def fit(self, X, y):
        """Fit the complete AutoML pipeline."""

        X_df = self._to_dataframe(X)
        y_array = np.asarray(y)
        if self.task == "classification":
            stratify = y_array
        else:
            stratify = None

        X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
            X_df,
            y_array,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=stratify,
        )

        with self._parent_mlflow_run():
            self._log_pipeline_params(X_df)
            self.label_encoder_ = None
            if self.task == "classification":
                self.label_encoder_ = LabelEncoder()
                y_train = self.label_encoder_.fit_transform(y_train_raw)
                y_test = self.label_encoder_.transform(y_test_raw)
            else:
                y_train = y_train_raw.astype(float)
                y_test = y_test_raw.astype(float)

            self.preprocessor_ = AutoPreprocessor()
            X_train_processed = self.preprocessor_.fit_transform(X_train_raw)
            X_test_processed = self.preprocessor_.transform(X_test_raw)
            feature_names = self.preprocessor_.get_feature_names_out()

            self.feature_selector_ = AutoFeatureSelector(
                task=self.task,
                strategies=self.feature_strategies,
                vote_threshold=self.vote_threshold,
                random_state=self.random_state,
                cv=self.cv,
            )
            X_train_selected = self.feature_selector_.fit_transform(
                X_train_processed,
                y_train,
                feature_names=feature_names,
            )
            X_test_selected = self.feature_selector_.transform(X_test_processed)
            if X_train_selected.shape[1] == 0:
                raise ValueError(
                    "Feature selection produced zero features. Lower vote_threshold or use more strategies."
                )

            self.hpo_engine_ = HPOEngine(
                task=self.task,
                n_trials=self.n_trials,
                cv=self.cv,
                metric=self.metric,
                random_state=self.random_state,
                experiment_name=self.experiment_name,
            )
            model_zoo = get_model_zoo(self.task, self.models)
            if not model_zoo:
                raise ValueError("No models are available. Check the model names and installed dependencies.")

            self.hpo_results_ = self.hpo_engine_.optimize_all(model_zoo, X_train_selected, y_train)
            if not self.hpo_results_:
                raise RuntimeError("No models completed hyperparameter optimization.")

            self.evaluator_ = Evaluator(
                task=self.task,
                random_state=self.random_state,
                experiment_name=self.experiment_name,
            )
            self.explainer_ = Explainer(random_state=self.random_state)
            self.fitted_models_ = self._fit_optimized_models(self.hpo_results_, X_train_selected, y_train)
            self.best_result_ = self.hpo_results_[0]
            self.best_model_ = self.fitted_models_[self.best_result_["model_name"]]
            self.evaluation_results_ = self._evaluate_models(X_test_selected, y_test)
            self.leaderboard_ = self._build_leaderboard()

            self.X_train_selected_ = X_train_selected
            self.X_test_selected_ = X_test_selected
            self.y_train_ = y_train
            self.y_test_ = y_test
            self.X_train_raw_ = X_train_raw
            self.X_test_raw_ = X_test_raw

        return self

    def leaderboard(self) -> pd.DataFrame:
        check_is_fitted(self, "leaderboard_")
        return self.leaderboard_.copy()

    def save_best_model(self, path: str | Path) -> None:
        check_is_fitted(self, "best_model_")
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "preprocessor": self.preprocessor_,
                "feature_selector": self.feature_selector_,
                "model": self.best_model_,
                "metadata": {
                    "task": self.task,
                    "metric": self.hpo_engine_.metric,
                    "best_model_name": self.best_result_["model_name"],
                    "best_params": self.best_result_["best_params"],
                    "feature_names": self.feature_selector_.selected_features_.tolist(),
                },
                "label_encoder": self.label_encoder_,
            },
            output_path,
        )

    def predict(self, X_new):
        check_is_fitted(self, "best_model_")
        X_processed = self.preprocessor_.transform(self._to_dataframe(X_new, columns=self.input_columns_))
        X_selected = self.feature_selector_.transform(X_processed)
        predictions = self.best_model_.predict(X_selected)
        if self.label_encoder_ is not None:
            return self.label_encoder_.inverse_transform(predictions.astype(int))
        return predictions

    def predict_proba(self, X_new):
        check_is_fitted(self, "best_model_")
        if not hasattr(self.best_model_, "predict_proba"):
            raise AttributeError(f"{self.best_result_['model_name']} does not support predict_proba().")
        X_processed = self.preprocessor_.transform(self._to_dataframe(X_new, columns=self.input_columns_))
        X_selected = self.feature_selector_.transform(X_processed)
        return self.best_model_.predict_proba(X_selected)

    def _fit_optimized_models(self, hpo_results: list[dict], X_train, y_train) -> dict[str, object]:
        fitted_models = {}
        for result in hpo_results:
            params = {**result["fixed_params"], **result["best_params"]}
            model = result["model_class"](**params)
            model.fit(X_train, y_train)
            fitted_models[result["model_name"]] = model
        return fitted_models

    def _evaluate_models(self, X_test, y_test) -> dict[str, dict[str, float]]:
        return {
            model_name: self.evaluator_.evaluate(model, X_test, y_test, model_name=model_name)
            for model_name, model in self.fitted_models_.items()
        }

    def _build_leaderboard(self) -> pd.DataFrame:
        rows = []
        for result in self.hpo_results_:
            model_name = result["model_name"]
            row = {
                "model": model_name,
                "best_score": result["best_score"],
                "metric": result["metric"],
                "best_params": result["best_params"],
            }
            for metric_name, value in self.evaluation_results_.get(model_name, {}).items():
                row[f"test_{metric_name}"] = value
            rows.append(row)
        return pd.DataFrame(rows).sort_values("best_score", ascending=False).reset_index(drop=True)

    def _log_pipeline_params(self, X: pd.DataFrame) -> None:
        self.input_columns_ = list(X.columns)
        if mlflow is None:
            return
        try:
            mlflow.log_params(
                {
                    "task": self.task,
                    "test_size": self.test_size,
                    "n_trials": self.n_trials,
                    "cv": self.cv,
                    "vote_threshold": self.vote_threshold,
                    "models": ",".join(self.models or []),
                    "feature_strategies": ",".join(self.feature_strategies or ["kbest", "rfecv", "shap"]),
                    "n_rows": len(X),
                    "n_columns": X.shape[1],
                }
            )
        except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
            LOGGER.warning("Could not log pipeline parameters to MLflow: %s", exc)

    def _parent_mlflow_run(self):
        if mlflow is None:
            return nullcontext()
        mlflow.set_experiment(self.experiment_name)
        nested = mlflow.active_run() is not None
        return mlflow.start_run(run_name="AutoMLPipeline", nested=nested)

    def _to_dataframe(self, X, columns: Sequence[str] | None = None) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            frame = X.copy()
        else:
            frame = pd.DataFrame(X, columns=columns)
        if columns is not None:
            frame = frame[list(columns)]
        return frame
