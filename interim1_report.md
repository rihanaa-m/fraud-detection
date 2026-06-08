# Interim-1 Submission Report

## Overview
This interim-1 submission covers Task 1: data understanding and preprocessing for the fraud detection project.

## Data Cleaning and Preprocessing
- Credit card dataset rows: 283726, duplicates removed: 1081, missing values: 0

- Fraud dataset rows: 151112, duplicates removed: 0, missing values: 0

### Key preprocessing steps
- Parse `signup_time` and `purchase_time` as timestamps.
- Convert `ip_address` to integer and map to country ranges.
- Create derived time features such as hour, day of week, and month.
- Add `time_since_signup_hours` and `time_since_signup_days`.
- Add `transactions_per_user` as a user-level velocity feature.

## Exploratory Data Analysis (EDA) Insights
- Fraud dataset class distribution: {0: 136961, 1: 14151}
- Credit card dataset class distribution: {0: 283253, 1: 473}
- Top countries in fraud dataset: {'United States': 59222, 'Australia': 21228, 'China': 12038, 'Japan': 7918, 'United Kingdom': 4492, 'Korea Republic of': 4162, 'Germany': 3647, 'France': 3163, 'Canada': 2981, 'Brazil': 2961}

## Feature Engineering Choices
- `time_since_signup_days`: captures purchase delay after account creation, helpful for fraud risk modeling.
- `purchase_value_log`: reduces skew in transaction values.
- `transactions_per_user`: captures user transaction frequency and velocity.
- `country`: IP-to-country mapping supports geolocation-based fraud patterns.

## Class Imbalance Handling Strategy
- Original fraud class distribution: {0: 136961, 1: 14151}.
- The dataset is highly imbalanced, requiring resampling for model training.
- Resampling strategy: Random undersampling because imbalanced-learn is not installed

## Deliverables
- Cleaned datasets: `creditcard_cleaned.csv`, `fraud_data_cleaned.csv`.
- EDA visuals: saved under the `figures/` directory.
- Feature engineering documentation included in this report.
- Class imbalance summary and proposed training resampling strategy.