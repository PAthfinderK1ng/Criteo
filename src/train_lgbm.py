import argparse
import pandas as pd
import lightgbm as lgb
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, log_loss
from .config import NUMERICAL_FEATURES, CATEGORICAL_FEATURES, LABEL_COL
from .data import load_data

def train(data_path, sample_rows):
    # 1. Load Data
    print(f"Loading data from {data_path} with sample={sample_rows}...")
    df = load_data(data_path, sample=sample_rows)
    
    # Drop rows where label is NaN
    df = df.dropna(subset=[LABEL_COL])
    
    # 2. Preprocessing
    print("Preprocessing for LightGBM...")
    
    # Option B: Use LightGBM Native Categorical Support
    # Reason: LightGBM uses a histogram-based algorithm (Fisher optimal split) for categorical features,
    # which is often more efficient and accurate than OneHotEncoding for high-cardinality features.
    # It requires input columns to be of 'category' dtype (pandas).
    
    # Handle Numeric Features (LightGBM handles NaN automatically, but explicit cleaning is good practice)
    for col in NUMERICAL_FEATURES:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        
    # Handle Categorical Features
    for col in CATEGORICAL_FEATURES:
        # Fill NaNs with a placeholder string to treat "missing" as a category
        df[col] = df[col].fillna("MISSING")
        # Convert to category type so LightGBM recognizes them
        df[col] = df[col].astype("category")

    X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    y = df[LABEL_COL]

    # Split Data
    print("Splitting train/test...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create LightGBM Datasets
    # LightGBM infers categorical features from pandas category dtype
    train_data = lgb.Dataset(X_train, label=y_train)
    test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)
    
    # 3. Train
    # Optimized Key Parameters:
    # 1. learning_rate: Lowered to 0.05 for better generalization (requires more rounds).
    # 2. num_leaves: Increased to 63 to capture more non-linearity.
    # 3. min_data_in_leaf: Set to 100 to prevent overfitting on long-tail data.
    # 4. Regularization: Added L1/L2 lambda to reduce variance.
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
    
    print("Training LightGBM model (Optimized)...")
    bst = lgb.train(
        params,
        train_data,
        num_boost_round=1000,
        valid_sets=[train_data, test_data],
        callbacks=[lgb.log_evaluation(period=50), lgb.early_stopping(stopping_rounds=50)]
    )
    
    # 4. Evaluate
    print("Evaluating...")
    # Predict returns probability for positive class
    y_pred = bst.predict(X_test, num_iteration=bst.best_iteration)
    
    auc = roc_auc_score(y_test, y_pred)
    ll = log_loss(y_test, y_pred)
    
    metrics = {
        "AUC": auc,
        "logloss": ll
    }
    print(f"Metrics: {metrics}")
    
    # 5. Save Model
    os.makedirs("models", exist_ok=True)
    model_path = os.path.join("models", "lgbm.txt")
    print(f"Saving model to {model_path}...")
    bst.save_model(model_path)
    
    # 6. Save Metrics
    os.makedirs("reports", exist_ok=True)
    metrics_path = os.path.join("reports", "lgbm_metrics.json")
    print(f"Saving metrics to {metrics_path}...")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to dataset")
    parser.add_argument("--sample", type=int, default=None, help="Number of rows to sample")
    
    args = parser.parse_args()
    
    train(args.data, args.sample)
