# Fraud Detection with Explainable AI

An end-to-end financial fraud detection project built in a VS Code Python notebook. The workflow combines feature engineering, XGBoost, SHAP explainability, threshold tuning, and Optuna-based hyperparameter search to balance fraud recall with precision.

## Project Summary

The notebook in this repository loads a synthetic financial transactions dataset, prepares features for modeling, trains an XGBoost classifier, and evaluates the model with both standard metrics and explainability tools.

The main goal is not only to predict fraud, but also to understand why the model makes its decisions.

## What the Notebook Covers

- Dataset inspection and cleaning
- Feature engineering from timestamps and transaction metadata
- Label encoding for categorical columns
- Train/test splitting with stratification
- Class imbalance handling using `scale_pos_weight`
- Baseline XGBoost model training
- SHAP global and local explanations
- Precision-recall threshold analysis
- Confusion matrix and precision-recall curve visualization
- Optuna-based hyperparameter tuning

## Repository Contents

- `Automl.ipynb` - main analysis and modeling notebook
- `synthetic_fraud_400k.csv` - dataset expected in the workspace root
- `readme.md` - project overview and setup notes

## Dataset

The notebook expects the dataset to be available locally as:

`synthetic_fraud_400k.csv`

Place the CSV file in the same folder as the notebook unless you update the `DATA_FILE` path in the first notebook cell.

The dataset contains approximately 404,000 transactions and includes behavioral, transactional, and contextual signals such as:

- account age
- home location
- transaction amount
- transaction type
- device and location attributes
- fraud label

## Environment Setup

Recommended Python packages:

- numpy
- pandas
- scikit-learn
- xgboost
- shap
- matplotlib
- seaborn
- optuna

If you are using the notebook in VS Code, open `Automl.ipynb`, select a Python kernel, and install the dependencies if they are not already present.

## How to Run

1. Open `Automl.ipynb` in VS Code.
2. Make sure `synthetic_fraud_400k.csv` is in the workspace root.
3. Run the notebook cells from top to bottom.
4. Review the classification report, ROC-AUC, SHAP plots, and threshold analysis outputs.

## Modeling Approach

The notebook uses an XGBoost classifier because it performs well on tabular data and works effectively with imbalanced classification problems.

Key modeling steps:

- drop identifier columns that do not help prediction
- extract hour, day, and month from timestamps
- encode categorical variables
- split the data using a stratified train/test split
- adjust for class imbalance with `scale_pos_weight`
- evaluate probabilities and classification decisions separately

A second pass removes engineered leakage-prone features before retraining the model.

## Explainability

SHAP is used in two ways:

- global explanation through summary plots
- local explanation through force plots for individual fraud predictions

This makes the model easier to inspect and helps identify which behaviors are most associated with fraud.

## Reported Results

The notebook reports strong overall discrimination performance, with a ROC-AUC near 0.98 on the cleaned model.

After threshold tuning, the notebook emphasizes the practical tradeoff between catching more fraud cases and limiting false positives.

## Key Takeaways

- Fraud detection is heavily driven by behavioral anomalies rather than transaction amount alone.
- Class imbalance handling is essential for useful fraud predictions.
- Leakage-prone features should be removed before final model training.
- Explainability is important for trust and model review in financial use cases.

## Future Improvements

- Real-time fraud scoring pipeline
- Model deployment with FastAPI or Flask
- Drift monitoring and retraining strategy
- Sequence-aware modeling for transaction history

## Notes

The notebook was converted from a Kaggle-style environment to run in VS Code with local files. Kaggle-only paths and startup instructions were removed so the workflow now uses the current workspace directory instead.