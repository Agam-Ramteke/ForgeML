# AutoML Pipeline & Hyperparameter Optimization

An end-to-end Automated Machine Learning (AutoML) system built with Python to streamline the machine learning workflow through automated preprocessing, feature selection, model selection, hyperparameter tuning, evaluation, and visualization.

## Features

* Automated data preprocessing
* Missing value handling
* Feature scaling and encoding
* Automatic feature selection
* Multiple ML model training and comparison
* Hyperparameter optimization
* Automatic best model selection
* Performance evaluation and visualization
* Interactive dashboard support
* Model export functionality

## Tech Stack

* Python
* Scikit-learn
* Pandas
* NumPy
* Optuna
* Streamlit
* Matplotlib / Plotly

## Workflow

```text
Dataset Upload
      ↓
Data Preprocessing
      ↓
Feature Selection
      ↓
Model Selection
      ↓
Hyperparameter Optimization
      ↓
Model Evaluation
      ↓
Best Model Export
```

## Supported Tasks

* Classification
* Regression

## Project Structure

```text
AutoML/
│
├── data/
├── models/
├── pipeline/
├── app/
│
├── preprocess.py
├── feature_selection.py
├── model_selection.py
├── hyperparameter_tuning.py
├── evaluation.py
├── main.py
└── requirements.txt
```

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/AutoML.git
cd AutoML
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run main.py
```

## Objectives

* Simplify machine learning experimentation
* Reduce repetitive ML development tasks
* Automate model optimization
* Provide a modular AutoML framework
* Enable rapid prototyping for ML projects

## Future Enhancements

* SHAP explainability integration
* Deep learning support
* MLflow experiment tracking
* Cloud deployment
* Real-time prediction API
* Distributed training support

## License

This project is licensed under the MIT License.

## Author

Developed as an internship project focused on AutoML and Hyperparameter Optimization.
