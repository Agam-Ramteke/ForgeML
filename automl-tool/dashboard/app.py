"""Streamlit dashboard for the AutoML portfolio project."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from automl.pipeline import AutoMLPipeline


st.set_page_config(page_title="AutoML HPO Tool", page_icon="ML", layout="wide")


@st.cache_data(show_spinner=False)
def load_csv(uploaded_bytes: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(uploaded_bytes))


@st.cache_data(show_spinner=False)
def load_openml_dataset(dataset_id: int):
    import openml

    dataset = openml.datasets.get_dataset(dataset_id)
    X, y, _, _ = dataset.get_data(
        dataset_format="dataframe",
        target=dataset.default_target_attribute,
    )
    frame = X.copy()
    frame[dataset.default_target_attribute] = y
    return frame, dataset.default_target_attribute


def sidebar_controls():
    st.sidebar.header("Experiment")
    dataset_source = st.sidebar.radio("Dataset source", ["CSV upload", "OpenML ID"])
    uploaded_file = None
    openml_id = None
    if dataset_source == "CSV upload":
        uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])
    else:
        openml_id = st.sidebar.number_input("OpenML ID", min_value=1, value=31, step=1)

    task = st.sidebar.selectbox("Task type", ["classification", "regression"])
    n_trials = st.sidebar.slider("Optuna trials", min_value=3, max_value=100, value=20, step=1)
    cv_folds = st.sidebar.slider("CV folds", min_value=2, max_value=10, value=5, step=1)
    model_options = (
        ["RandomForest", "XGBoost", "LightGBM", "CatBoost", "LogisticRegression", "ExtraTrees"]
        if task == "classification"
        else ["RandomForest", "XGBoost", "LightGBM", "Ridge"]
    )
    models = st.sidebar.multiselect("Models", model_options, default=model_options[:3])
    feature_strategies = st.sidebar.multiselect(
        "Feature strategies",
        ["kbest", "rfecv", "boruta", "shap"],
        default=["kbest", "rfecv", "shap"],
    )
    vote_threshold = st.sidebar.slider("Vote threshold", min_value=1, max_value=4, value=2, step=1)
    run = st.sidebar.button("Run AutoML", type="primary")

    return {
        "dataset_source": dataset_source,
        "uploaded_file": uploaded_file,
        "openml_id": openml_id,
        "task": task,
        "n_trials": n_trials,
        "cv_folds": cv_folds,
        "models": models,
        "feature_strategies": feature_strategies,
        "vote_threshold": vote_threshold,
        "run": run,
    }


def load_dataset_from_controls(controls):
    if controls["dataset_source"] == "CSV upload":
        uploaded_file = controls["uploaded_file"]
        if uploaded_file is None:
            return None, None
        frame = load_csv(uploaded_file.getvalue())
        target = st.sidebar.selectbox("Target column", frame.columns, index=len(frame.columns) - 1)
        return frame, target

    try:
        return load_openml_dataset(int(controls["openml_id"]))
    except (ImportError, ValueError, RuntimeError, ConnectionError) as exc:
        st.error(f"Could not load OpenML dataset: {exc}")
        return None, None


def run_pipeline(frame: pd.DataFrame, target: str, controls: dict):
    X = frame.drop(columns=[target])
    y = frame[target]
    pipeline = AutoMLPipeline(
        task=controls["task"],
        test_size=0.2,
        n_trials=controls["n_trials"],
        cv=controls["cv_folds"],
        vote_threshold=controls["vote_threshold"],
        feature_strategies=controls["feature_strategies"],
        metric="roc_auc" if controls["task"] == "classification" else "neg_root_mean_squared_error",
        experiment_name="Streamlit_AutoML",
        models=controls["models"],
        random_state=42,
    )
    pipeline.fit(X, y)
    return pipeline


def render_feature_votes(pipeline: AutoMLPipeline):
    report = pipeline.feature_selector_.report().sort_values("vote_count", ascending=False).head(40)
    fig = px.bar(
        report,
        x="feature_name",
        y="vote_count",
        color="selected",
        color_discrete_map={True: "#2e7d32", False: "#c62828"},
        title="Feature Selection Votes",
    )
    fig.update_layout(xaxis_title="", yaxis_title="Votes", xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)


def render_hpo_history(pipeline: AutoMLPipeline):
    tabs = st.tabs([result["model_name"] for result in pipeline.hpo_results_])
    for tab, result in zip(tabs, pipeline.hpo_results_):
        with tab:
            completed_trials = [
                trial
                for trial in result["study"].trials
                if trial.value is not None and trial.state.name == "COMPLETE"
            ]
            if not completed_trials:
                st.info("No completed trials for this model.")
                continue
            values = [trial.value for trial in completed_trials]
            history = pd.DataFrame(
                {
                    "trial": [trial.number for trial in completed_trials],
                    "value": values,
                    "best_so_far": np.maximum.accumulate(values),
                }
            )
            fig = px.line(
                history,
                x="trial",
                y=["value", "best_so_far"],
                title=f"{result['model_name']} HPO History",
            )
            st.plotly_chart(fig, use_container_width=True)


def render_results(frame: pd.DataFrame, target: str, pipeline: AutoMLPipeline):
    st.subheader("Dataset Preview")
    st.dataframe(frame.head(50), use_container_width=True)

    st.subheader("Leaderboard")
    leaderboard = pipeline.leaderboard()
    st.dataframe(
        leaderboard.style.highlight_max(subset=["best_score"], color="#d8f3dc"),
        use_container_width=True,
    )

    st.subheader("Feature Selection")
    render_feature_votes(pipeline)

    st.subheader("HPO History")
    render_hpo_history(pipeline)

    if pipeline.task == "classification":
        st.subheader("Classification Curves")
        roc_fig = pipeline.evaluator_.plot_roc_curves(
            pipeline.fitted_models_,
            pipeline.X_test_selected_,
            pipeline.y_test_,
        )
        pr_fig = pipeline.evaluator_.plot_pr_curves(
            pipeline.fitted_models_,
            pipeline.X_test_selected_,
            pipeline.y_test_,
        )
        col1, col2 = st.columns(2)
        col1.pyplot(roc_fig, clear_figure=True)
        col2.pyplot(pr_fig, clear_figure=True)

        st.subheader("Confusion Matrix")
        confusion_fig = pipeline.evaluator_.plot_confusion_matrix(
            pipeline.best_model_,
            pipeline.X_test_selected_,
            pipeline.y_test_,
            model_name=pipeline.best_result_["model_name"],
        )
        st.pyplot(confusion_fig, clear_figure=True)

    st.subheader("SHAP Summary")
    try:
        selected_names = pipeline.feature_selector_.selected_features_.tolist()
        shap_frame = pd.DataFrame(pipeline.X_test_selected_, columns=selected_names)
        shap_fig = pipeline.explainer_.shap_summary_plot(
            pipeline.best_model_,
            shap_frame,
            feature_names=selected_names,
        )
        st.pyplot(shap_fig, clear_figure=True)
    except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
        st.error(str(exc))


def main():
    st.title("AutoML and Hyperparameter Optimization")
    controls = sidebar_controls()
    frame, target = load_dataset_from_controls(controls)

    if frame is not None and target is not None and controls["run"]:
        if not controls["models"]:
            st.error("Select at least one model.")
            return
        if not controls["feature_strategies"]:
            st.error("Select at least one feature selection strategy.")
            return
        with st.spinner("Running preprocessing, feature selection, HPO, and evaluation..."):
            try:
                pipeline = run_pipeline(frame, target, controls)
                st.session_state["automl_results"] = {
                    "frame": frame,
                    "target": target,
                    "pipeline": pipeline,
                }
            except (ImportError, ValueError, RuntimeError, TypeError, AttributeError) as exc:
                st.error(str(exc))
                return

    stored = st.session_state.get("automl_results")
    if stored is None:
        st.info("Upload a CSV or choose an OpenML dataset, then run AutoML.")
        return

    render_results(stored["frame"], stored["target"], stored["pipeline"])


if __name__ == "__main__":
    main()
