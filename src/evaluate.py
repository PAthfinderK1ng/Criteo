import joblib
import lightgbm as lgb
import pandas as pd
import json
import os
import argparse
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import train_test_split
from .data import load_data
from .config import LABEL_COL, NUMERICAL_FEATURES, CATEGORICAL_FEATURES

def load_lr_model(path="models/lr_pipeline.joblib"):
    print(f"Loading LR model from {path}...")
    if not os.path.exists(path):
        print("LR model not found.")
        return None
    return joblib.load(path)

def load_lgbm_model(path="models/lgbm.txt"):
    print(f"Loading LightGBM model from {path}...")
    if not os.path.exists(path):
        print("LightGBM model not found.")
        return None
    return lgb.Booster(model_file=path)

def evaluate_models(data_path, sample):
    print(f"Loading data for evaluation from {data_path} (sample={sample})...")
    df = load_data(data_path, sample=sample)
    
    # Drop rows with NaN labels for evaluation
    df = df.dropna(subset=[LABEL_COL])
    
    # Replicate the split used in training to get the hold-out set
    print("Splitting data (random_state=42)...")
    _, X_test, _, y_test = train_test_split(
        df, df[LABEL_COL], test_size=0.2, random_state=42, stratify=df[LABEL_COL]
    )
    
    results = {}

    # Evaluate LR
    lr_model = load_lr_model()
    if lr_model:
        # Preprocessing handled by pipeline
        # LR Pipeline expects raw dataframe columns (it selects internal columns itself)
        # But wait, looking at features.py, get_feature_columns uses columns starting with I/C.
        # The pipeline expects X to be the DataFrame with those columns.
        print("Evaluating Logistic Regression...")
        # Note: X_test here contains all columns including label potentially if we didn't drop it from X.
        # But train_test_split was called on 'df'. X_test is a DataFrame.
        # We need to ensure X_test has the feature columns.
        X_test_lr = X_test[NUMERICAL_FEATURES + CATEGORICAL_FEATURES] 
        
        y_pred_lr = lr_model.predict_proba(X_test_lr)[:, 1]
        results['LR'] = {
            'auc': roc_auc_score(y_test, y_pred_lr),
            'logloss': log_loss(y_test, y_pred_lr)
        }
        print(f"LR Metrics: {results['LR']}")

    # Evaluate LightGBM
    lgbm_model = load_lgbm_model()
    if lgbm_model:
        print("Evaluating LightGBM...")
        # LGBM needs specific preprocessing (numeric->float, category->category type)
        X_test_lgbm = X_test.copy()
        for col in NUMERICAL_FEATURES:
            X_test_lgbm[col] = pd.to_numeric(X_test_lgbm[col], errors='coerce')
        for col in CATEGORICAL_FEATURES:
            X_test_lgbm[col] = X_test_lgbm[col].fillna("MISSING").astype("category")
            
        X_test_lgbm = X_test_lgbm[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
        
        y_pred_lgbm = lgbm_model.predict(X_test_lgbm)
        results['LightGBM'] = {
            'auc': roc_auc_score(y_test, y_pred_lgbm),
            'logloss': log_loss(y_test, y_pred_lgbm)
        }
        print(f"LightGBM Metrics: {results['LightGBM']}")

    # Generate Report
    if 'LR' in results and 'LightGBM' in results:
        generate_report(results)
    else:
        print("Could not compare models because one or both are missing.")

def generate_report(results):
    lr = results['LR']
    lgbm = results['LightGBM']
    
    auc_lift = (lgbm['auc'] - lr['auc']) / lr['auc'] * 100
    logloss_reduction = (lr['logloss'] - lgbm['logloss']) / lr['logloss'] * 100
    
    report_content = f"""# Model Comparison Report

## Metrics
| Model | AUC | LogLoss |
|-------|-----|---------|
| Logistic Regression | {lr['auc']:.4f} | {lr['logloss']:.4f} |
| LightGBM | **{lgbm['auc']:.4f}** | **{lgbm['logloss']:.4f}** |

## Improvement (LightGBM vs LR)
- **AUC Lift**: +{auc_lift:.2f}%
- **LogLoss Reduction**: -{logloss_reduction:.2f}%

*Evaluation on 20% hold-out set from training split.*
"""
    os.makedirs("reports", exist_ok=True)
    report_path = os.path.join("reports", "compare.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    
    print(f"Comparison report saved to {report_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/Criteo_1M_with_nans.csv", help="Path to distinct validation set or raw data to split")
    parser.add_argument("--sample", type=int, default=300000, help="Number of rows to sample for eval (should match training if checking consistent split)")
    
    args = parser.parse_args()
    
    evaluate_models(args.data, args.sample)
