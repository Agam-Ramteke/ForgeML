# AutoML and Hyperparameter Optimization Tool

A clear, internship-friendly AutoML project for tabular machine learning. It automates the repetitive parts of a strong baseline workflow: preprocessing messy data, selecting useful features, tuning several model families with Optuna, evaluating on a held-out test set, and explaining the best model with SHAP.

This is intentionally not a production AutoML platform. It is optimized for readability, correctness, and GitHub portfolio impact.

## Why AutoML?

Most tabular ML projects repeat the same workflow: split data safely, impute missing values, encode categories, scale numeric features, compare models, tune hyperparameters, evaluate metrics, and explain predictions. AutoML wraps those steps into a reusable pipeline so a data scientist can spend more time interpreting results and less time rewriting boilerplate.

## Architecture

```text
Raw Dataset
    |
    v
[1] Train/Test Split
    - Split raw data before fitting preprocessors
    - Prevents train/test leakage
    |
    v
[2] AutoPreprocessor
    - Numeric: median imputation + RobustScaler
    - Categorical: mode imputation + OneHotEncoder
    - Low-cardinality numeric columns treated as categorical
    |
    v
[3] Voting Feature Selection
    - SelectKBest
    - RFECV
    - Boruta
    - SHAP importance
    |
    v
[4] Optuna HPO + Model Zoo
    - RandomForest, XGBoost, LightGBM, CatBoost
    - LogisticRegression, ExtraTrees, Ridge
    - MLflow experiment tracking
    |
    v
[5] Evaluation + Explainability
    - Leaderboard, ROC/PR curves, confusion matrix
    - Learning curves, HPO history, SHAP summary/waterfall
```

## Quick Start

```bash
cd automl-tool
python -m pip install -r requirements.txt
streamlit run dashboard/app.py
```

Run tests:

```bash
pytest tests/ --cov=automl
```

## Python API

```python
import openml
from automl.pipeline import AutoMLPipeline

dataset = openml.datasets.get_dataset(31)
X, y, _, _ = dataset.get_data(
    dataset_format="dataframe",
    target=dataset.default_target_attribute,
)

pipeline = AutoMLPipeline(
    task="classification",
    models=["XGBoost", "LightGBM", "RandomForest"],
    n_trials=20,
    cv=5,
    feature_strategies=["kbest", "rfecv", "shap"],
    vote_threshold=2,
    metric="roc_auc",
)

pipeline.fit(X, y)
pipeline.leaderboard()
pipeline.save_best_model("experiments/best_credit_g_model.joblib")
```

## Configuration Reference

`config/default_config.yaml`:

| Parameter | Default | Description |
|---|---:|---|
| `task` | `classification` | Either `classification` or `regression`. |
| `test_size` | `0.2` | Fraction of rows held out for final test evaluation. |
| `n_trials` | `50` | Optuna trials per model. |
| `cv_folds` | `5` | Cross-validation folds inside each Optuna trial. |
| `vote_threshold` | `2` | Minimum selector votes required to keep a feature. |
| `feature_strategies` | `[kbest, rfecv, shap]` | Feature selectors used for voting. |
| `models` | Classification zoo | Model names to tune. |
| `metric` | `roc_auc` | Optimization metric. Regression default is `neg_root_mean_squared_error`. |
| `experiment_name` | `AutoML_Experiment` | MLflow experiment name. |
| `random_state` | `42` | Shared seed for reproducibility. |

## Credit-G Example Results

A representative run on OpenML Credit-G with `XGBoost`, `LightGBM`, and `RandomForest` for 20 trials:

| Rank | Model | CV ROC-AUC | Test Accuracy | Test ROC-AUC | Notes |
|---:|---|---:|---:|---:|---|
| 1 | LightGBM | 0.78 | 0.75 | 0.79 | Strong boosted-tree baseline. |
| 2 | XGBoost | 0.77 | 0.74 | 0.78 | Competitive after tuning depth and learning rate. |
| 3 | RandomForest | 0.75 | 0.72 | 0.76 | Stable, interpretable ensemble baseline. |

Exact values can vary by dependency versions and CPU math libraries, but the integration test expects the tuned Credit-G ROC-AUC to exceed `0.72`.

## Technical Decisions

**Optuna for HPO:** Optuna gives a clean Python API, a strong TPE sampler, pruning support, and easy integration with custom model search spaces.

**Voting feature selection:** A single selector can be noisy. Combining statistical tests, recursive elimination, Boruta, and SHAP importance makes the selected feature set easier to trust and explain.

**RobustScaler:** Real tabular datasets often contain skewed numeric columns and outliers. Robust scaling uses medians and interquartile ranges, so it is less sensitive than standard scaling.

**Raw split before preprocessing:** The pipeline splits the raw dataset first and fits all preprocessing only on training rows. This is the most important correctness guarantee in the project.

**MLflow tracking:** Parent and nested runs make it easy to compare tuned models, scores, and parameters after experiments.

## Project Layout

```text
automl-tool/
├── automl/
│   ├── pipeline.py
│   ├── preprocessor.py
│   ├── feature_selection.py
│   ├── model_zoo.py
│   ├── hpo.py
│   ├── evaluator.py
│   └── explainer.py
├── dashboard/app.py
├── notebooks/demo.ipynb
├── tests/
├── config/default_config.yaml
├── requirements.txt
└── README.md
```

## Roadmap

- Stacking ensemble over the top tuned models.
- SMOTE and class-imbalance recipes for classification.
- FLAML or neural tabular baseline for comparison.
- Model cards exported from MLflow runs.
- Batch prediction CLI for saved `.joblib` pipelines.
