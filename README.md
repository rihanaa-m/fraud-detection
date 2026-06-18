# Fraud Detection Project

A comprehensive fraud detection system using machine learning to identify high-risk transactions before approval. This project covers end-to-end data analysis, feature engineering, model training, evaluation, and explainability using SHAP values.

## Business Objective

- Build an interpretable fraud detection pipeline that can identify high-risk transactions before approval
- Protect revenue by reducing false approvals of fraudulent payments while preserving legitimate customer activity
- Enable future explanations for risk decisions using feature importance and model explainability techniques

## Project Structure

```
fraud-detection/
├── data/
│   ├── raw/           # Raw datasets (gitignored)
│   └── processed/     # Cleaned and processed datasets
├── figures/           # EDA visualizations, confusion matrices, SHAP plots
├── models/            # Saved model artifacts (.pkl files)
├── results/           # Model performance metrics and summaries
├── scripts/           # Runnable scripts
│   ├── interim1_submission.py  # Data cleaning and EDA
│   └── modeling.py             # Model training and evaluation
├── notebooks/         # Jupyter notebooks for exploration
└── requirements.txt   # Python dependencies
```

## Datasets

### Fraud Dataset
- **Source**: E-commerce transaction data
- **Size**: 151,112 transactions
- **Features**: User demographics, transaction details, IP geolocation, temporal patterns
- **Class Distribution**: 9.36% fraudulent, 90.64% legitimate

### Credit Card Dataset
- **Source**: Credit card transactions
- **Size**: 283,726 transactions
- **Features**: Anonymized V1-V28 features, Time, Amount
- **Class Distribution**: Highly imbalanced (0.17% fraudulent)

## Setup Instructions

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd fraud-detection
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Place raw datasets in `data/raw/`:
   - `Fraud_Data.csv`
   - `creditcard.csv`
   - `IpAddress_to_Country.csv`

### Running the Pipeline

#### Step 1: Data Cleaning and EDA (Task 1)
```bash
python scripts/interim1_submission.py
```
This script:
- Cleans and preprocesses both datasets
- Performs feature engineering (time features, IP-to-country mapping, transaction velocity)
- Generates EDA visualizations
- Handles class imbalance with SMOTE resampling
- Creates train/test splits

#### Step 2: Model Training and Evaluation (Task 2)
```bash
python scripts/modeling.py
```
This script:
- Trains 4 models: XGBoost, LightGBM, Random Forest, Logistic Regression
- Evaluates using PR-AUC, ROC-AUC, F1-Score, Precision, Recall
- Generates confusion matrices and feature importance plots
- Creates SHAP explainability plots for best models
- Saves model artifacts and performance metrics

## Model Performance

### Fraud Dataset
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|-------|----------|-----------|--------|----------|---------|--------|
| **LightGBM** | 0.928 | 0.635 | 0.542 | 0.585 | 0.766 | **0.619** |
| XGBoost | 0.912 | 0.530 | 0.547 | 0.539 | 0.766 | 0.617 |
| RandomForest | 0.894 | 0.447 | 0.560 | 0.497 | 0.764 | 0.619 |
| LogisticRegression | 0.729 | 0.203 | 0.648 | 0.309 | 0.720 | 0.283 |

**Best Model**: LightGBM (PR-AUC: 0.619)

### Credit Card Dataset
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|-------|----------|-----------|--------|----------|---------|--------|
| **XGBoost** | 0.999 | 0.945 | 0.726 | 0.821 | 0.975 | **0.793** |
| RandomForest | 0.999 | 0.971 | 0.705 | 0.817 | 0.969 | 0.787 |
| LogisticRegression | 0.999 | 0.857 | 0.568 | 0.684 | 0.934 | 0.630 |
| LightGBM | 0.998 | 0.352 | 0.389 | 0.370 | 0.582 | 0.276 |

**Best Model**: XGBoost (PR-AUC: 0.793)

## Key Features

### Fraud Dataset
- `time_since_signup_days`: Captures purchase delay after account creation
- `purchase_value_log`: Reduces skew in transaction values
- `transactions_per_user`: Captures user transaction frequency
- `country`: IP-to-country mapping for geolocation risk
- `purchase_dayofweek`: Temporal fraud seasonality

### Credit Card Dataset
- V1-V28: PCA-transformed features (anonymized)
- Time: Time elapsed since first transaction
- Amount: Transaction amount

## Explainability

SHAP (SHapley Additive exPlanations) plots are generated for the best-performing models to provide interpretability:

- **Fraud Dataset (LightGBM)**: SHAP plots show which features drive fraud predictions
- **Credit Card Dataset (XGBoost)**: SHAP plots explain feature contributions to risk scores

## Evaluation Metrics

Given the highly imbalanced nature of fraud detection, we prioritize:
- **PR-AUC (Precision-Recall AUC)**: Primary metric for imbalanced classification
- **F1-Score**: Balance between precision and recall
- **ROC-AUC**: Overall ranking performance
- **Recall**: Ability to catch actual fraud cases
- **Precision**: Minimize false positives

## Artifacts

### Figures
- EDA visualizations: Class distributions, purchase patterns, geographic analysis
- Confusion matrices for all models
- Feature importance plots
- SHAP summary and bar plots for best models

### Models
- Saved model artifacts in `.pkl` format for both datasets
- All 4 models saved for each dataset

### Results
- CSV files with detailed performance metrics
- JSON summary with best model selections

## Future Improvements

- Hyperparameter tuning with cross-validation
- Ensemble methods for improved performance
- Real-time inference pipeline
- Concept drift monitoring
- Additional feature engineering (behavioral patterns)
