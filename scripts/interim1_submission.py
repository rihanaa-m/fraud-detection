import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

try:
    from imblearn.over_sampling import SMOTE
except ImportError:
    SMOTE = None

# Project root is parent of scripts/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def find_file(filename: str) -> Path:
    candidates = [RAW_DIR / filename, PROJECT_ROOT / filename, Path.cwd() / filename]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"Could not find {filename} in expected locations: {candidates}")


def load_data():
    creditcard = pd.read_csv(find_file("creditcard.csv"))
    fraud = pd.read_csv(find_file("Fraud_Data.csv"))
    ip_map = pd.read_csv(find_file("IpAddress_to_Country.csv"))
    return creditcard, fraud, ip_map


def clean_creditcard(df: pd.DataFrame) -> pd.DataFrame:
    df_clean = df.copy()
    df_clean = df_clean.drop_duplicates()
    if df_clean["Time"].dtype != np.int64 and not np.issubdtype(df_clean["Time"].dtype, np.integer):
        df_clean["Time"] = pd.to_numeric(df_clean["Time"], errors="coerce").fillna(0).astype(int)
    df_clean["Amount"] = pd.to_numeric(df_clean["Amount"], errors="coerce").fillna(0.0)
    df_clean["Class"] = df_clean["Class"].astype(int)
    return df_clean


def clean_fraud_data(df: pd.DataFrame) -> pd.DataFrame:
    df_clean = df.copy()
    df_clean = df_clean.drop_duplicates()
    df_clean["signup_time"] = pd.to_datetime(df_clean["signup_time"], errors="coerce")
    df_clean["purchase_time"] = pd.to_datetime(df_clean["purchase_time"], errors="coerce")
    df_clean["purchase_value"] = pd.to_numeric(df_clean["purchase_value"], errors="coerce").fillna(0.0)
    df_clean["age"] = pd.to_numeric(df_clean["age"], errors="coerce").fillna(0).astype(int)
    df_clean["ip_address"] = pd.to_numeric(df_clean["ip_address"], errors="coerce").fillna(0).astype(int)
    df_clean["class"] = df_clean["class"].astype(int)
    return df_clean


def map_ip_to_country(df: pd.DataFrame, ip_map: pd.DataFrame) -> pd.DataFrame:
    ip_map_clean = ip_map.copy()
    ip_map_clean = ip_map_clean.drop_duplicates()
    ip_map_clean["lower_bound_ip_address"] = ip_map_clean["lower_bound_ip_address"].astype(int)
    ip_map_clean["upper_bound_ip_address"] = ip_map_clean["upper_bound_ip_address"].astype(int)
    ip_map_sorted = ip_map_clean.sort_values("lower_bound_ip_address").reset_index(drop=True)

    df_sorted = df.sort_values("ip_address").reset_index(drop=True)
    df_sorted = pd.merge_asof(
        df_sorted,
        ip_map_sorted[["lower_bound_ip_address", "country"]].rename(columns={"lower_bound_ip_address": "ip_address"}),
        on="ip_address",
        direction="backward",
    )
    df_sorted["country"] = df_sorted["country"].fillna("Unknown")
    df_sorted = df_sorted.sort_index()
    return df_sorted


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["signup_hour"] = df["signup_time"].dt.hour
    df["signup_dayofweek"] = df["signup_time"].dt.dayofweek
    df["signup_month"] = df["signup_time"].dt.month
    df["purchase_hour"] = df["purchase_time"].dt.hour
    df["purchase_dayofweek"] = df["purchase_time"].dt.dayofweek
    df["purchase_month"] = df["purchase_time"].dt.month
    df["time_since_signup_hours"] = (
        (df["purchase_time"] - df["signup_time"]).dt.total_seconds() / 3600.0
    ).fillna(0.0)
    df["time_since_signup_days"] = (df["time_since_signup_hours"] / 24.0).round(2)
    df["signup_to_purchase_days"] = df["time_since_signup_days"]
    df["purchase_value_log"] = np.log1p(df["purchase_value"])
    user_tx_count = df.groupby("user_id")["purchase_value"].transform("count")
    df["transactions_per_user"] = user_tx_count
    return df


def save_mode_figures(df_fraud: pd.DataFrame, df_credit: pd.DataFrame):
    plt.figure(figsize=(8, 5))
    sns.countplot(x="class", data=df_fraud)
    plt.title("Fraud Data Class Distribution")
    plt.savefig(FIG_DIR / "fraud_class_distribution.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.countplot(x="Class", data=df_credit)
    plt.title("Credit Card Data Class Distribution")
    plt.savefig(FIG_DIR / "creditcard_class_distribution.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.histplot(df_fraud["purchase_value"], bins=40, kde=True)
    plt.title("Fraud Dataset Purchase Value Distribution")
    plt.savefig(FIG_DIR / "fraud_purchase_value_distribution.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.countplot(x="purchase_dayofweek", hue="class", data=df_fraud)
    plt.title("Fraud by Purchase Day of Week")
    plt.savefig(FIG_DIR / "fraud_purchase_dayofweek.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.countplot(x="country", order=df_fraud["country"].value_counts().head(10).index, data=df_fraud)
    plt.title("Top 10 Countries by Purchase Count")
    plt.xticks(rotation=45)
    plt.savefig(FIG_DIR / "fraud_top_countries.png", bbox_inches="tight")
    plt.close()


def create_balance_report(df: pd.DataFrame, label_col: str) -> dict:
    dist = df[label_col].value_counts().sort_index()
    total = len(df)
    return {
        "distribution": dist.to_dict(),
        "total": int(total),
        "ratios": {int(k): float(v / total) for k, v in dist.to_dict().items()},
    }


def resample_training_set(df: pd.DataFrame, label_col: str):
    X = df.drop(columns=[label_col])
    y = df[label_col]
    x_train, x_holdout, y_train, y_holdout = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )
    train = x_train.copy()
    train[label_col] = y_train
    if SMOTE is not None:
        smote = SMOTE(random_state=42)
        X_res, y_res = smote.fit_resample(x_train.select_dtypes(include=[np.number]), y_train)
        train_resampled = pd.DataFrame(X_res, columns=x_train.select_dtypes(include=[np.number]).columns)
        train_resampled[label_col] = y_res
        strategy = "SMOTE oversampling applied to numeric training features"
    else:
        minority = train[train[label_col] == 1]
        majority = train[train[label_col] == 0]
        majority_down = majority.sample(n=len(minority), random_state=42)
        train_resampled = pd.concat([majority_down, minority], axis=0).sample(frac=1, random_state=42)
        strategy = "Random undersampling because imbalanced-learn is not installed"
    return train_resampled, x_holdout.assign(**{label_col: y_holdout}), strategy


def write_report(summary: dict):
    report_path = PROJECT_ROOT / "interim1_report.md"
    lines = [
        "# Interim-1 Submission Report",
        "",
        "## Overview",
        "This interim-1 submission covers Task 1: data understanding and preprocessing for the fraud detection project.",
        "",
        "## Data Cleaning and Preprocessing",
        f"- Credit card dataset rows: {summary['creditcard_rows']}"
        f", duplicates removed: {summary['creditcard_duplicates']}"
        f", missing values: {summary['creditcard_missing']}",
        "",
        f"- Fraud dataset rows: {summary['fraud_rows']}, duplicates removed: {summary['fraud_duplicates']}, missing values: {summary['fraud_missing']}",
        "",
        "### Key preprocessing steps",
        "- Parse `signup_time` and `purchase_time` as timestamps.",
        "- Convert `ip_address` to integer and map to country ranges.",
        "- Create derived time features such as hour, day of week, and month.",
        "- Add `time_since_signup_hours` and `time_since_signup_days`.",
        "- Add `transactions_per_user` as a user-level velocity feature.",
        "",
        "## Exploratory Data Analysis (EDA) Insights",
        f"- Fraud dataset class distribution: {summary['fraud_class_distribution']}",
        f"- Credit card dataset class distribution: {summary['creditcard_class_distribution']}",
        f"- Top countries in fraud dataset: {summary['top_countries']}",
        "",
        "## Feature Engineering Choices",
        "- `time_since_signup_days`: captures purchase delay after account creation, helpful for fraud risk modeling.",
        "- `purchase_value_log`: reduces skew in transaction values.",
        "- `transactions_per_user`: captures user transaction frequency and velocity.",
        "- `country`: IP-to-country mapping supports geolocation-based fraud patterns.",
        "",
        "## Class Imbalance Handling Strategy",
        f"- Original fraud class distribution: {summary['fraud_class_distribution']}.",
        "- The dataset is highly imbalanced, requiring resampling for model training.",
        f"- Resampling strategy: {summary['resampling_strategy']}",
        "",
        "## Deliverables",
        "- Cleaned datasets: `creditcard_cleaned.csv`, `fraud_data_cleaned.csv`.",
        "- EDA visuals: saved under the `figures/` directory.",
        "- Feature engineering documentation included in this report.",
        "- Class imbalance summary and proposed training resampling strategy.",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to {report_path}")


def main():
    creditcard, fraud, ip_map = load_data()
    creditcard_clean = clean_creditcard(creditcard)
    fraud_clean = clean_fraud_data(fraud)
    fraud_clean = map_ip_to_country(fraud_clean, ip_map)
    fraud_clean = add_time_features(fraud_clean)

    creditcard_clean.to_csv(PROCESSED_DIR / "creditcard_cleaned.csv", index=False)
    fraud_clean.to_csv(PROCESSED_DIR / "fraud_data_cleaned.csv", index=False)

    save_mode_figures(fraud_clean, creditcard_clean)

    summary = {
        "creditcard_rows": len(creditcard_clean),
        "creditcard_duplicates": int(creditcard.shape[0] - creditcard_clean.shape[0]),
        "creditcard_missing": int(creditcard_clean.isna().sum().sum()),
        "fraud_rows": len(fraud_clean),
        "fraud_duplicates": int(fraud.shape[0] - fraud_clean.shape[0]),
        "fraud_missing": int(fraud_clean.isna().sum().sum()),
        "fraud_class_distribution": create_balance_report(fraud_clean, "class")['distribution'],
        "creditcard_class_distribution": create_balance_report(creditcard_clean, "Class")['distribution'],
        "top_countries": fraud_clean["country"].value_counts().head(10).to_dict(),
    }

    train_resampled, holdout, resampling_strategy = resample_training_set(fraud_clean, "class")
    summary["resampling_strategy"] = resampling_strategy
    train_resampled.to_csv(PROCESSED_DIR / "fraud_train_resampled.csv", index=False)
    holdout.to_csv(PROCESSED_DIR / "fraud_holdout.csv", index=False)

    write_report(summary)
    print("Interim-1 submission artifacts created under the project folder.")


if __name__ == "__main__":
    main()
