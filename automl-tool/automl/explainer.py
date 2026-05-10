"""SHAP-based model explanation helpers."""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)


class Explainer:
    """Create SHAP summary and waterfall figures for fitted models."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def shap_summary_plot(self, model, X, feature_names=None, max_samples: int = 200):
        """Return a SHAP summary figure for a fitted model."""

        try:
            import shap

            X_sample, resolved_names = self._sample_frame(X, feature_names, max_samples)
            shap_values, _explainer, _expected_value = self._shap_values(model, X_sample)
            plot_values = self._select_class_values(shap_values)

            plt.figure(figsize=(10, 7))
            shap.summary_plot(
                plot_values,
                X_sample,
                feature_names=resolved_names,
                show=False,
            )
            fig = plt.gcf()
            fig.tight_layout()
            return fig
        except (ImportError, ValueError, RuntimeError, TypeError, AttributeError) as exc:
            message = f"Could not create SHAP summary plot: {exc}"
            LOGGER.warning(message)
            raise RuntimeError(message) from exc

    def shap_waterfall_plot(self, model, X_row, feature_names=None):
        """Return a SHAP waterfall figure for one prediction."""

        try:
            import shap

            row_frame, resolved_names = self._single_row_frame(X_row, feature_names)
            shap_values, _explainer, expected_value = self._shap_values(model, row_frame)
            values = self._select_class_values(shap_values)
            base_value = self._select_base_value(expected_value)

            explanation = shap.Explanation(
                values=np.asarray(values).reshape(-1),
                base_values=base_value,
                data=row_frame.iloc[0].to_numpy(),
                feature_names=resolved_names,
            )
            plt.figure(figsize=(10, 6))
            shap.plots.waterfall(explanation, show=False)
            fig = plt.gcf()
            fig.tight_layout()
            return fig
        except (ImportError, ValueError, RuntimeError, TypeError, AttributeError) as exc:
            message = f"Could not create SHAP waterfall plot: {exc}"
            LOGGER.warning(message)
            raise RuntimeError(message) from exc

    def _shap_values(self, model, X: pd.DataFrame):
        import shap

        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X)
            return shap_values, explainer, explainer.expected_value
        except (ValueError, RuntimeError, TypeError, AttributeError) as tree_exc:
            LOGGER.info("TreeExplainer failed, falling back to KernelExplainer: %s", tree_exc)
            background = shap.sample(X, min(50, len(X)), random_state=self.random_state)
            predict_fn = model.predict_proba if hasattr(model, "predict_proba") else model.predict
            explainer = shap.KernelExplainer(predict_fn, background)
            shap_values = explainer.shap_values(X, nsamples=100)
            return shap_values, explainer, explainer.expected_value

    def _sample_frame(self, X, feature_names, max_samples: int) -> tuple[pd.DataFrame, list[str]]:
        frame, names = self._to_frame(X, feature_names)
        sample_size = min(max_samples, len(frame))
        return (
            frame.sample(n=sample_size, random_state=self.random_state)
            if sample_size < len(frame)
            else frame.copy()
        ), names

    def _single_row_frame(self, X_row, feature_names) -> tuple[pd.DataFrame, list[str]]:
        frame, names = self._to_frame(X_row, feature_names)
        if len(frame) != 1:
            frame = frame.iloc[[0]].copy()
        return frame, names

    def _to_frame(self, X, feature_names) -> tuple[pd.DataFrame, list[str]]:
        if isinstance(X, pd.DataFrame):
            frame = X.copy()
        elif isinstance(X, pd.Series):
            frame = X.to_frame().T
        else:
            array = np.asarray(X)
            if array.ndim == 1:
                array = array.reshape(1, -1)
            names = feature_names or [f"feature_{index}" for index in range(array.shape[1])]
            frame = pd.DataFrame(array, columns=names)

        names = list(feature_names) if feature_names is not None else list(frame.columns)
        frame.columns = names
        return frame, names

    def _select_class_values(self, shap_values):
        if isinstance(shap_values, list):
            index = 1 if len(shap_values) > 1 else 0
            return shap_values[index]

        values = np.asarray(shap_values)
        if values.ndim == 3:
            class_index = 1 if values.shape[2] > 1 else 0
            return values[:, :, class_index]
        return values

    def _select_base_value(self, expected_value) -> float:
        values = np.asarray(expected_value)
        if values.ndim == 0:
            return float(values)
        index = 1 if values.shape[0] > 1 else 0
        return float(values[index])
