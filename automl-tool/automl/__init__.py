"""Readable AutoML toolkit for internship portfolio projects."""

__all__ = [
    "AutoMLPipeline",
    "AutoPreprocessor",
    "AutoFeatureSelector",
    "get_model_zoo",
    "HPOEngine",
    "Evaluator",
    "Explainer",
]


def __getattr__(name):
    """Lazily import public classes so submodules remain independently usable."""

    if name == "AutoMLPipeline":
        from automl.pipeline import AutoMLPipeline

        return AutoMLPipeline
    if name == "AutoPreprocessor":
        from automl.preprocessor import AutoPreprocessor

        return AutoPreprocessor
    if name == "AutoFeatureSelector":
        from automl.feature_selection import AutoFeatureSelector

        return AutoFeatureSelector
    if name == "get_model_zoo":
        from automl.model_zoo import get_model_zoo

        return get_model_zoo
    if name == "HPOEngine":
        from automl.hpo import HPOEngine

        return HPOEngine
    if name == "Evaluator":
        from automl.evaluator import Evaluator

        return Evaluator
    if name == "Explainer":
        from automl.explainer import Explainer

        return Explainer
    raise AttributeError(f"module 'automl' has no attribute {name!r}")
