# Interim-1 Submission Report

## Overview
This report documents Task 1 for the fraud detection project: defining the business objective, understanding the datasets, cleaning and preprocessing the data, exploring patterns, and defining the next steps for modeling and explainability.

### Business objective
- Build an interpretable fraud detection pipeline that can identify high-risk transactions before approval.
- Protect revenue by reducing false approvals of fraudulent payments while preserving legitimate customer activity.
- Enable future explanations for risk decisions using feature importance and model explainability techniques.

### Scope of this interim submission
- Data understanding for the fraud dataset and credit card dataset.
- Data quality assessment, feature engineering, and class imbalance handling.
- Exploratory data analysis with supporting visuals and evidence.
- Recommendations for modeling and explainability in subsequent tasks.

## Data sources and quality assessment
- Fraud dataset: `Fraud_Data.csv` (151,112 transactions).
- Credit card dataset: `creditcard.csv` (283,726 transactions).
- IP-to-country mapping: `IpAddress_to_Country.csv`.

### Data cleaning results
- Fraud dataset: 151,112 rows, 0 duplicates, 0 missing values after cleaning.
- Credit card dataset: 283,726 rows, 0 duplicates, 0 missing values after cleaning.

### Key preprocessing steps
- Parsed `signup_time` and `purchase_time` as timestamps.
- Converted `ip_address` values to integers and mapped to country names.
- Engineered time features: purchase hour, purchase day of week, purchase month.
- Created customer velocity features: `time_since_signup_hours`, `time_since_signup_days`, `transactions_per_user`.
- Applied log transformation to `purchase_value` with `purchase_value_log` to reduce skew.

## Exploratory Data Analysis (EDA) insights
### Fraud class imbalance
- Fraud dataset class distribution: 136,961 clean transactions, 14,151 fraud transactions.
- Fraud rate: 9.36% fraudulent, 90.64% legitimate.

### Transaction and customer patterns
- Median purchase value: $35.00; mean purchase value: $36.94.
- Purchase values range from $9.00 to $154.00.
- Median customer age: 33 years.
- Time from signup to purchase has median 57.02 days and max 120 days.

### Geographic patterns
- Top 10 countries by transaction count:

| Country | Transactions | Share |
|---|---|---|
| United States | 59,222 | 39.2% |
| Australia | 21,228 | 14.1% |
| China | 12,038 | 8.0% |
| Japan | 7,918 | 5.2% |
| United Kingdom | 4,492 | 3.0% |
| Korea Republic of | 4,162 | 2.8% |
| Germany | 3,647 | 2.4% |
| France | 3,163 | 2.1% |
| Canada | 2,981 | 2.0% |
| Brazil | 2,961 | 2.0% |

### Temporal fraud signal
- Fraud proportion varies by day of week:
  - Monday: 9.62%
  - Tuesday: 7.83%
  - Wednesday: 8.03%
  - Thursday: 9.82%
  - Friday: 10.18%
  - Saturday: 9.93%
  - Sunday: 10.09%
- The highest fraud risk is on Friday and Sunday, suggesting temporal seasonality.

### Visual evidence generated
The following figures support the EDA findings and are available in the `figures/` directory:
- `fraud_class_distribution.png`
- `creditcard_class_distribution.png`
- `fraud_purchase_value_distribution.png`
- `fraud_purchase_dayofweek.png`
- `fraud_top_countries.png`

## Feature engineering and risk signal selection
- `time_since_signup_days`: captures time-based risk for new accounts and late-acting fraud.
- `purchase_value_log`: normalizes the transaction amount distribution.
- `transactions_per_user`: encodes user behavior and transaction velocity.
- `country`: captures geolocation risk patterns where fraud is concentrated.
- `purchase_dayofweek`: encodes temporal fraud seasonality.

## Class imbalance handling strategy
- The fraud dataset is imbalanced with a 9.36% fraud rate.
- Training set resampling was prepared using either SMOTE oversampling or random undersampling when `imbalanced-learn` is unavailable.
- Balanced training data is stored as `fraud_train_resampled.csv`; holdout evaluation data is stored as `fraud_holdout.csv`.

## Recommended next steps for modeling and explainability
1. Model selection
   - Train tree-based models such as XGBoost, LightGBM, or Random Forest for initial performance.
   - Compare with logistic regression for a transparent baseline.
2. Evaluation metrics
   - Use precision, recall, F1-score, ROC-AUC, and PR-AUC to measure fraud detection performance under class imbalance.
   - Focus on recall for fraud detection while controlling false positive rate.
3. Explainability
   - Use SHAP or feature importance to explain which features drive risk predictions.
   - Validate that high-risk decisions align with business logic (e.g. sudden high `purchase_value`, unusual country, short time since signup).
4. Production readiness
   - Build data validation checks for timestamp parsing, country mapping, and missing values.
   - Install monitoring for concept drift in purchase value, country mix, and fraud rate.

## Conclusion
This interim report now clearly defines the business objective, documents the data cleaning and EDA process, and provides evidence-backed findings with supporting visuals. The next phase will focus on model training, evaluation, and explainable fraud scoring for deployment.