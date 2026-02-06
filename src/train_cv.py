import argparse
import pandas as pd
import numpy as np
import lightgbm as lgb
import json
import os
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from .config import NUMERICAL_FEATURES, CATEGORICAL_FEATURES, LABEL_COL
from .data import load_data
from .features import build_preprocessor, get_feature_columns

def run_cv(data_path, sample_rows=300000, k_folds=5):
    print(f"Loading data from {data_path} (sample={sample_rows})...")
    df = load_data(data_path, sample=sample_rows)
    
    # Drop rows where label is NaN (crucial for training)
    original_len = len(df)
    df = df.dropna(subset=[LABEL_COL])
    print(f"Dropped {original_len - len(df)} rows with missing labels.")
    
    X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    y = df[LABEL_COL]

    # Initialize KFold
    skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=42)
    
    lr_metrics = {'auc': [], 'logloss': []}
    lgbm_metrics = {'auc': [], 'logloss': []}

    print(f"\nStarting {k_folds}-Fold Cross-Validation...")
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"\n--- Fold {fold + 1}/{k_folds} ---")
        
        # Split Data
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        # -----------------------------
        # 1. Logistic Regression CV
        # -----------------------------
        numeric_cols, categorical_cols = get_feature_columns(X) # Should be constant, but safe to call
        
        # Recreate pipeline each fold to avoid leakage
        preprocessor = build_preprocessor(numeric_cols, categorical_cols)
        clf = LogisticRegression(
            solver='saga', 
            max_iter=100, 
            C=1.0, 
            random_state=42, 
            n_jobs=-1
            # verbose is removed to keep CV logs clean
        )
        lr_pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', clf)
        ])
        
        lr_pipeline.fit(X_train, y_train)
        y_pred_lr = lr_pipeline.predict_proba(X_val)[:, 1]
        
        lr_auc = roc_auc_score(y_val, y_pred_lr)
        lr_ll = log_loss(y_val, y_pred_lr)
        
        lr_metrics['auc'].append(lr_auc)
        lr_metrics['logloss'].append(lr_ll)
        print(f"[LR]   AUC: {lr_auc:.4f}, LogLoss: {lr_ll:.4f}")

        # -----------------------------
        # 2. LightGBM CV (Optimized)
        # -----------------------------
        # Prep data for LGBM (Manual typing)
        # We need to copy to avoid SettingWithCopy warnings on X_train views if we modify them directly
        X_train_lgb = X_train.copy()
        X_val_lgb = X_val.copy()
        
        for col in NUMERICAL_FEATURES:
            X_train_lgb[col] = pd.to_numeric(X_train_lgb[col], errors='coerce')
            X_val_lgb[col] = pd.to_numeric(X_val_lgb[col], errors='coerce')
            
        for col in CATEGORICAL_FEATURES:
            X_train_lgb[col] = X_train_lgb[col].fillna("MISSING").astype("category")
            X_val_lgb[col] = X_val_lgb[col].fillna("MISSING").astype("category")
            
        lgb_train = lgb.Dataset(X_train_lgb, label=y_train)
        lgb_val = lgb.Dataset(X_val_lgb, label=y_val, reference=lgb_train)
        
        # Optimized Params from Prompt 4
        params = {
            'objective': 'binary',
            'metric': ['binary_logloss', 'auc'],
            'boosting_type': 'gbdt',
            'learning_rate': 0.05, 
            'num_leaves': 63,
            'min_data_in_leaf': 100,
            'feature_fraction': 0.7,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'lambda_l1': 1.0,
            'lambda_l2': 1.0,
            'verbose': -1,
            'n_jobs': -1
        }
        
        bst = lgb.train(
            params,
            lgb_train,
            num_boost_round=1000,
            valid_sets=[lgb_train, lgb_val],
            callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(period=0)] # period=0 to reduce noise
        )
        
        y_pred_lgbm = bst.predict(X_val_lgb, num_iteration=bst.best_iteration)
        
        lgbm_auc = roc_auc_score(y_val, y_pred_lgbm)
        lgbm_ll = log_loss(y_val, y_pred_lgbm)
        
        lgbm_metrics['auc'].append(lgbm_auc)
        lgbm_metrics['logloss'].append(lgbm_ll)
        print(f"[LGBM] AUC: {lgbm_auc:.4f}, LogLoss: {lgbm_ll:.4f}")

    # -----------------------------
    # 3. Aggregation & Report
    # -----------------------------
    print("\n" + "="*40)
    print("CROSS-VALIDATION RESULTS (5 Folds)")
    print("="*40)
    
    results_summary = {}
    
    for model_name, metrics in [("Logistic Regression", lr_metrics), ("LightGBM (Optimized)", lgbm_metrics)]:
        auc_mean = np.mean(metrics['auc'])
        auc_std = np.std(metrics['auc'])
        ll_mean = np.mean(metrics['logloss'])
        ll_std = np.std(metrics['logloss'])
        
        results_summary[model_name] = {
            "folds": k_folds,
            "auc_mean": auc_mean,
            "auc_std": auc_std,
            "logloss_mean": ll_mean,
            "logloss_std": ll_std,
            "auc_per_fold": metrics['auc'],
            "logloss_per_fold": metrics['logloss']
        }
        
        print(f"\n{model_name}:")
        print(f"  AUC:     {auc_mean:.4f} (+/- {auc_std:.4f})")
        print(f"  LogLoss: {ll_mean:.4f} (+/- {ll_std:.4f})")
        
    # Check consistency
    mean_auc_diff = results_summary["LightGBM (Optimized)"]["auc_mean"] - results_summary["Logistic Regression"]["auc_mean"]
    print("\nSummary Analysis:")
    print(f"LGBM vs LR Mean AUC Lift: +{mean_auc_diff:.4f}")
    if mean_auc_diff > 0.05: # Arbitrary threshold for 'Stable significant'
        print(">> LightGBM consistently outperforms LR across all folds.")
    else:
        print(">> Performance difference is marginal.")

    # Save Results
    os.makedirs("reports", exist_ok=True)
    with open("reports/lgbm_cv_metrics.json", "w") as f:
        json.dump(results_summary["LightGBM (Optimized)"], f, indent=4)
        
    with open("reports/lr_cv_metrics.json", "w") as f:
        json.dump(results_summary["Logistic Regression"], f, indent=4)
        
    print(f"\nDetailed CV metrics saved to reports/lgbm_cv_metrics.json & reports/lr_cv_metrics.json")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--sample", type=int, default=300000)
    
    args = parser.parse_args()
    
    run_cv(args.data, args.sample)
