import os
from pathlib import Path
import json
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_recall_curve,
    auc,
    f1_score,
    precision_score,
    recall_score
)
import xgboost as xgb
import lightgbm as lgb
import shap

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "figures"
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

# Create directories
FIG_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_fraud_data():
    """Load fraud dataset cleaned files."""
    train = pd.read_csv(DATA_DIR / "fraud_train_resampled.csv")
    holdout = pd.read_csv(DATA_DIR / "fraud_holdout.csv")
    return train, holdout


def load_creditcard_data():
    """Load credit card dataset cleaned file."""
    df = pd.read_csv(DATA_DIR / "creditcard_cleaned.csv")
    return df


def prepare_fraud_features(train_df, test_df):
    """Prepare features for fraud dataset modeling."""
    # Select numeric features for modeling
    numeric_features = [
        'purchase_value', 'age', 'ip_address',
        'signup_hour', 'signup_dayofweek', 'signup_month',
        'purchase_hour', 'purchase_dayofweek', 'purchase_month',
        'time_since_signup_hours', 'time_since_signup_days',
        'purchase_value_log', 'transactions_per_user'
    ]
    
    # Filter to available columns
    available_features = [f for f in numeric_features if f in train_df.columns]
    
    X_train = train_df[available_features].fillna(0)
    y_train = train_df['class']
    
    X_test = test_df[available_features].fillna(0)
    y_test = test_df['class']
    
    return X_train, X_test, y_train, y_test, available_features


def prepare_creditcard_features(df):
    """Prepare features for credit card dataset modeling."""
    # All V features plus Time and Amount
    feature_cols = [col for col in df.columns if col.startswith('V')] + ['Time', 'Amount']
    
    X = df[feature_cols].fillna(0)
    y = df['Class']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    return X_train, X_test, y_train, y_test, feature_cols


def evaluate_model(model, X_test, y_test, model_name):
    """Evaluate model and return metrics."""
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        'model': model_name,
        'accuracy': float((y_pred == y_test).mean()),
        'precision': float(precision_score(y_test, y_pred)),
        'recall': float(recall_score(y_test, y_pred)),
        'f1_score': float(f1_score(y_test, y_pred)),
        'roc_auc': float(roc_auc_score(y_test, y_pred_proba)),
    }
    
    # Calculate PR-AUC
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    metrics['pr_auc'] = float(auc(recall, precision))
    
    return metrics, y_pred, y_pred_proba


def train_xgboost(X_train, y_train, **params):
    """Train XGBoost model."""
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss',
        **params
    )
    model.fit(X_train, y_train)
    return model


def train_lightgbm(X_train, y_train, **params):
    """Train LightGBM model."""
    model = lgb.LGBMClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        verbose=-1,
        **params
    )
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train, **params):
    """Train Random Forest model."""
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1,
        **params
    )
    model.fit(X_train, y_train)
    return model


def train_logistic_regression(X_train, y_train, **params):
    """Train Logistic Regression model."""
    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        n_jobs=-1,
        **params
    )
    model.fit(X_train, y_train)
    return model


def plot_confusion_matrix(y_test, y_pred, model_name, dataset_name):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {model_name} ({dataset_name})')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(FIG_DIR / f'cm_{model_name}_{dataset_name}.png', bbox_inches='tight', dpi=150)
    plt.close()


def plot_feature_importance(model, feature_names, model_name, dataset_name, top_n=15):
    """Plot and save feature importance."""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
    else:
        return
    
    indices = np.argsort(importances)[::-1][:top_n]
    
    plt.figure(figsize=(10, 6))
    plt.title(f'Feature Importance - {model_name} ({dataset_name})')
    plt.bar(range(len(indices)), importances[indices])
    plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(FIG_DIR / f'fi_{model_name}_{dataset_name}.png', bbox_inches='tight', dpi=150)
    plt.close()


def generate_shap_plots(model, X_test, feature_names, model_name, dataset_name, max_samples=100):
    """Generate SHAP plots for model explainability."""
    try:
        # Sample data for SHAP to avoid memory issues
        if X_test.shape[0] > max_samples:
            sample_idx = np.random.choice(X_test.shape[0], max_samples, replace=False)
            X_sample = X_test.iloc[sample_idx]
        else:
            X_sample = X_test
        
        # Create SHAP explainer
        if isinstance(model, (xgb.XGBClassifier, lgb.LGBMClassifier)):
            explainer = shap.TreeExplainer(model)
        else:
            explainer = shap.LinearExplainer(model, X_sample)
        
        shap_values = explainer.shap_values(X_sample)
        
        # Summary plot
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
        plt.title(f'SHAP Summary - {model_name} ({dataset_name})')
        plt.savefig(FIG_DIR / f'shap_summary_{model_name}_{dataset_name}.png', bbox_inches='tight', dpi=150)
        plt.close()
        
        # Feature importance plot
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names, plot_type="bar", show=False)
        plt.title(f'SHAP Feature Importance - {model_name} ({dataset_name})')
        plt.savefig(FIG_DIR / f'shap_bar_{model_name}_{dataset_name}.png', bbox_inches='tight', dpi=150)
        plt.close()
        
        return True
    except Exception as e:
        print(f"SHAP plotting failed for {model_name}: {e}")
        return False


def run_fraud_modeling():
    """Run modeling pipeline for fraud dataset."""
    print("=" * 60)
    print("Starting Fraud Dataset Modeling")
    print("=" * 60)
    
    train_df, test_df = load_fraud_data()
    X_train, X_test, y_train, y_test, feature_names = prepare_fraud_features(train_df, test_df)
    
    print(f"Training set size: {X_train.shape}")
    print(f"Test set size: {X_test.shape}")
    print(f"Features: {len(feature_names)}")
    
    models = {
        'XGBoost': train_xgboost(X_train, y_train),
        'LightGBM': train_lightgbm(X_train, y_train),
        'RandomForest': train_random_forest(X_train, y_train),
        'LogisticRegression': train_logistic_regression(X_train, y_train)
    }
    
    results = []
    best_model = None
    best_score = 0
    best_model_name = ''
    
    for model_name, model in models.items():
        print(f"\nEvaluating {model_name}...")
        metrics, y_pred, y_pred_proba = evaluate_model(model, X_test, y_test, model_name)
        results.append(metrics)
        
        print(f"  F1-Score: {metrics['f1_score']:.4f}")
        print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"  PR-AUC: {metrics['pr_auc']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        
        # Save model
        model_path = MODEL_DIR / f'fraud_{model_name.lower()}.pkl'
        import joblib
        joblib.dump(model, model_path)
        
        # Generate plots
        plot_confusion_matrix(y_test, y_pred, model_name, 'fraud')
        plot_feature_importance(model, feature_names, model_name, 'fraud')
        
        # Generate SHAP for best performing models
        if metrics['pr_auc'] > best_score:
            best_score = metrics['pr_auc']
            best_model = model
            best_model_name = model_name
    
    # Generate SHAP for best model
    print(f"\nGenerating SHAP plots for best model: {best_model_name}")
    generate_shap_plots(best_model, X_test, feature_names, best_model_name, 'fraud')
    
    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_DIR / 'fraud_model_results.csv', index=False)
    
    print("\n" + "=" * 60)
    print("Fraud Dataset Modeling Complete")
    print("=" * 60)
    print("\nModel Comparison:")
    print(results_df.to_string(index=False))
    
    return results_df, best_model_name


def run_creditcard_modeling():
    """Run modeling pipeline for credit card dataset."""
    print("\n" + "=" * 60)
    print("Starting Credit Card Dataset Modeling")
    print("=" * 60)
    
    df = load_creditcard_data()
    X_train, X_test, y_train, y_test, feature_names = prepare_creditcard_features(df)
    
    print(f"Training set size: {X_train.shape}")
    print(f"Test set size: {X_test.shape}")
    print(f"Features: {len(feature_names)}")
    
    models = {
        'XGBoost': train_xgboost(X_train, y_train),
        'LightGBM': train_lightgbm(X_train, y_train),
        'RandomForest': train_random_forest(X_train, y_train),
        'LogisticRegression': train_logistic_regression(X_train, y_train)
    }
    
    results = []
    best_model = None
    best_score = 0
    best_model_name = ''
    
    for model_name, model in models.items():
        print(f"\nEvaluating {model_name}...")
        metrics, y_pred, y_pred_proba = evaluate_model(model, X_test, y_test, model_name)
        results.append(metrics)
        
        print(f"  F1-Score: {metrics['f1_score']:.4f}")
        print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"  PR-AUC: {metrics['pr_auc']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        
        # Save model
        model_path = MODEL_DIR / f'creditcard_{model_name.lower()}.pkl'
        import joblib
        joblib.dump(model, model_path)
        
        # Generate plots
        plot_confusion_matrix(y_test, y_pred, model_name, 'creditcard')
        plot_feature_importance(model, feature_names, model_name, 'creditcard')
        
        # Track best model
        if metrics['pr_auc'] > best_score:
            best_score = metrics['pr_auc']
            best_model = model
            best_model_name = model_name
    
    # Generate SHAP for best model
    print(f"\nGenerating SHAP plots for best model: {best_model_name}")
    generate_shap_plots(best_model, X_test, feature_names, best_model_name, 'creditcard')
    
    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_DIR / 'creditcard_model_results.csv', index=False)
    
    print("\n" + "=" * 60)
    print("Credit Card Dataset Modeling Complete")
    print("=" * 60)
    print("\nModel Comparison:")
    print(results_df.to_string(index=False))
    
    return results_df, best_model_name


def main():
    """Main function to run all modeling pipelines."""
    print("\n" + "=" * 60)
    print("FRAUD DETECTION MODELING PIPELINE")
    print("=" * 60)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Run fraud dataset modeling
    fraud_results, fraud_best = run_fraud_modeling()
    
    # Run credit card dataset modeling
    creditcard_results, creditcard_best = run_creditcard_modeling()
    
    # Save summary
    summary = {
        'timestamp': datetime.now().isoformat(),
        'fraud_best_model': fraud_best,
        'creditcard_best_model': creditcard_best,
        'fraud_results': fraud_results.to_dict('records'),
        'creditcard_results': creditcard_results.to_dict('records')
    }
    
    with open(RESULTS_DIR / 'modeling_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("\n" + "=" * 60)
    print("MODELING PIPELINE COMPLETE")
    print("=" * 60)
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\nResults saved to: {RESULTS_DIR}")
    print(f"Figures saved to: {FIG_DIR}")
    print(f"Models saved to: {MODEL_DIR}")


if __name__ == "__main__":
    main()
