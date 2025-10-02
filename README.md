# Loan Approval Prediction

A simple beginner-friendly machine learning project to predict whether a loan application will be Approved or Rejected.
All work is done inside the single notebook: `loan_approval_prediction_description.ipynb` (no .py scripts).

## Goal
Build and evaluate a classification model focusing on:
- Precision
- Recall
- F1-Score

## Dataset
File: `loan_approval_dataset.csv`
- Target column: `loan_status` (values: `Approved`, `Rejected`)
- Other columns: mix of numeric and categorical features
- `loan_id` is an identifier (not used as a feature)

## Main Steps in the Notebook
1. Initial Exploration: load data, inspect shape, target balance
2. Basic Cleaning: strip text spaces, fix negative numeric values (set to NaN), split train/test
3. Preprocessing: median impute numerics + scale, most-frequent impute categoricals + one-hot encode
4. Model Training: Logistic Regression with class_weight='balanced'
5. Evaluation: precision, recall, F1, confusion matrix, classification report
6. Bonus 1: SMOTE oversampling + Logistic Regression (if `imbalanced-learn` installed)
7. Bonus 2: Compare Logistic Regression vs Decision Tree (with and without SMOTE)

## Metrics (Why These?)
- Precision: Of predicted Approved, how many were really Approved
- Recall: Of actual Approved, how many we caught
- F1: Balance between precision and recall (good for imbalance)

## How to Run
1. Install dependencies (see requirements below)
2. Open Jupyter
3. Run cells top to bottom
4. (Optional) Install `imbalanced-learn` to enable SMOTE cells

### Quick Install
```bash
pip install -r requirements.txt
```
If you only want the core (without SMOTE):
```bash
pip install pandas numpy scikit-learn jupyter
```
To add SMOTE support later:
```bash
pip install imbalanced-learn
```

## SMOTE Notes
SMOTE creates synthetic minority samples to balance the classes before fitting the model. When using SMOTE we remove `class_weight='balanced'` so we can see the oversampling effect by itself.

## Choosing Positive Class
We set `POS_LABEL = 'Approved'` so precision/recall/F1 refer to correctly predicting Approved loans. You can flip it to focus on Rejected instead.

## Adjusting / Extending
Ideas:
- Try more models (RandomForest, GradientBoosting)
- Add simple feature selection
- Tune hyperparameters (GridSearchCV)
- Add ROC-AUC metric

## Requirements Summary
See `requirements.txt` for a minimal list. `imbalanced-learn` is optional.

## License
See LICENSE file (if present) or treat as educational use.

## Contact / Learning Focus
This notebook is intentionally simple with only short title comments per cell to make it easier for someone still learning machine learning.

