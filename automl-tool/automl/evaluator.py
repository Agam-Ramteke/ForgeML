"""Model evaluation metrics and reusable plotting helpers."""

from __future__ import annotations

import logging
from contextlib import suppress

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    r2_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import KFold, StratifiedKFold, learning_curve
from sklearn.preprocessing import label_binarize

try:
    import mlflow
except ImportError:  # pragma: no cover - exercised only in minimal environments
    mlflow = None

LOGGER = logging.getLogger(__name__)


class Evaluator:
    """Evaluate fitted models and create portfolio-ready figures."""

    def __init__(
        self,
        task: str = "classification",
        random_state: int = 42,
        experiment_name: str = "AutoML_Experiment",
    ):
        self.task = task
        self.random_state = random_state
        self.experiment_name = experiment_name

    def evaluate(self, model, X_test, y_test, model_name: str = "model") -> dict[str, float]:
        if self.task == "classification":
            metrics = self._classification_metrics(model, X_test, y_test)
        else:
            metrics = self._regression_metrics(model, X_test, y_test)
        self._log_metrics(metrics, model_name)
        return metrics

    def _classification_metrics(self, model, X_test, y_test) -> dict[str, float]:
        y_true = np.asarray(y_test)
        y_pred = model.predict(X_test)
        y_score = self._prediction_scores(model, X_test)

        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, average="macro"),
            "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
        }
        with suppress(ValueError):
            metrics["roc_auc"] = self._roc_auc(y_true, y_score)
        with suppress(ValueError):
            metrics["average_precision"] = self._average_precision(y_true, y_score)
        return {key: float(value) for key, value in metrics.items()}

    def _regression_metrics(self, model, X_test, y_test) -> dict[str, float]:
        y_true = np.asarray(y_test)
        y_pred = model.predict(X_test)
        return {
            "rmse": float(mean_squared_error(y_true, y_pred, squared=False)),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred)),
        }

    def plot_roc_curves(self, models: dict[str, object], X_test, y_test):
        if self.task != "classification":
            raise ValueError("ROC curves are only available for classification.")

        fig, ax = plt.subplots(figsize=(8, 6))
        y_true = np.asarray(y_test)
        for model_name, model in models.items():
            try:
                y_score = self._prediction_scores(model, X_test)
                if y_score.ndim != 1:
                    y_score = y_score[:, 1]
                fpr, tpr, _ = roc_curve(y_true, y_score)
                auc_value = roc_auc_score(y_true, y_score)
                ax.plot(fpr, tpr, label=f"{model_name} (AUC={auc_value:.3f})")
            except (ValueError, AttributeError, IndexError) as exc:
                LOGGER.warning("Skipping ROC curve for %s: %s", model_name, exc)

        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
        ax.set_title("ROC Curves")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right")
        fig.tight_layout()
        return fig

    def plot_pr_curves(self, models: dict[str, object], X_test, y_test):
        if self.task != "classification":
            raise ValueError("Precision-recall curves are only available for classification.")

        fig, ax = plt.subplots(figsize=(8, 6))
        y_true = np.asarray(y_test)
        for model_name, model in models.items():
            try:
                y_score = self._prediction_scores(model, X_test)
                if y_score.ndim != 1:
                    y_score = y_score[:, 1]
                precision, recall, _ = precision_recall_curve(y_true, y_score)
                ap_value = average_precision_score(y_true, y_score)
                ax.plot(recall, precision, label=f"{model_name} (AP={ap_value:.3f})")
            except (ValueError, AttributeError, IndexError) as exc:
                LOGGER.warning("Skipping PR curve for %s: %s", model_name, exc)

        ax.set_title("Precision-Recall Curves")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend(loc="lower left")
        fig.tight_layout()
        return fig

    def plot_confusion_matrix(self, model, X_test, y_test, model_name: str = "Best Model"):
        if self.task != "classification":
            raise ValueError("Confusion matrices are only available for classification.")

        y_true = np.asarray(y_test)
        y_pred = model.predict(X_test)
        labels = np.unique(np.concatenate([y_true, y_pred]))
        matrix = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")

        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(
            matrix,
            annot=True,
            fmt=".1%",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            cbar=False,
            ax=ax,
        )
        ax.set_title(f"{model_name} Confusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        fig.tight_layout()
        return fig

    def plot_learning_curve(self, model, X, y, scoring: str | None = None, cv: int = 5):
        splitter = self._cv_splitter(y, cv)
        train_sizes, train_scores, cv_scores = learning_curve(
            model,
            X,
            y,
            cv=splitter,
            scoring=scoring,
            train_sizes=np.linspace(0.2, 1.0, 5),
            n_jobs=1,
        )

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(train_sizes, train_scores.mean(axis=1), marker="o", label="Train")
        ax.plot(train_sizes, cv_scores.mean(axis=1), marker="o", label="CV")
        ax.fill_between(
            train_sizes,
            train_scores.mean(axis=1) - train_scores.std(axis=1),
            train_scores.mean(axis=1) + train_scores.std(axis=1),
            alpha=0.15,
        )
        ax.fill_between(
            train_sizes,
            cv_scores.mean(axis=1) - cv_scores.std(axis=1),
            cv_scores.mean(axis=1) + cv_scores.std(axis=1),
            alpha=0.15,
        )
        ax.set_title("Learning Curve")
        ax.set_xlabel("Training Examples")
        ax.set_ylabel(scoring or "Score")
        ax.legend()
        fig.tight_layout()
        return fig

    def plot_hpo_history(self, study, model_name: str):
        completed = [
            trial
            for trial in study.trials
            if trial.value is not None and trial.state.name == "COMPLETE"
        ]
        trial_numbers = [trial.number for trial in completed]
        values = [trial.value for trial in completed]
        best_so_far = np.maximum.accumulate(values) if values else []

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(trial_numbers, values, marker="o", alpha=0.55, label="Trial value")
        ax.plot(trial_numbers, best_so_far, linewidth=2, label="Best so far")
        ax.set_title(f"{model_name} HPO History")
        ax.set_xlabel("Trial")
        ax.set_ylabel("Objective Value")
        ax.legend()
        fig.tight_layout()
        return fig

    def _prediction_scores(self, model, X):
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(X)
            if scores.shape[1] == 2:
                return scores[:, 1]
            return scores
        if hasattr(model, "decision_function"):
            return model.decision_function(X)
        return model.predict(X)

    def _roc_auc(self, y_true: np.ndarray, y_score: np.ndarray) -> float:
        classes = np.unique(y_true)
        if len(classes) == 2:
            return roc_auc_score(y_true, y_score)
        return roc_auc_score(y_true, y_score, multi_class="ovr", average="macro")

    def _average_precision(self, y_true: np.ndarray, y_score: np.ndarray) -> float:
        classes = np.unique(y_true)
        if len(classes) == 2:
            return average_precision_score(y_true, y_score)
        y_binary = label_binarize(y_true, classes=classes)
        return average_precision_score(y_binary, y_score, average="macro")

    def _cv_splitter(self, y, cv: int):
        if self.task == "classification":
            _, class_counts = np.unique(y, return_counts=True)
            n_splits = max(2, min(cv, int(class_counts.min())))
            return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        return KFold(n_splits=max(2, min(cv, len(y))), shuffle=True, random_state=self.random_state)

    def _log_metrics(self, metrics: dict[str, float], model_name: str) -> None:
        if mlflow is None:
            return
        try:
            mlflow.log_metrics({f"{model_name}_{key}": value for key, value in metrics.items()})
        except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
            LOGGER.warning("Could not log metrics for %s to MLflow: %s", model_name, exc)
