import argparse
import pandas as pd
import joblib
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, log_loss

from .data import load_data
from .features import build_preprocessor, get_feature_columns
from .config import LABEL_COL

def train(data_path, sample):
    print(f"Loading data from {data_path} (sample={sample})...")
    df = load_data(data_path, sample=sample)
    
    # Drop rows where label is NaN (crucial for stratify split and training)
    original_len = len(df)
    df = df.dropna(subset=[LABEL_COL])
    print(f"Dropped {original_len - len(df)} rows with missing labels.")

    # Identify feature columns
    numeric_cols, categorical_cols = get_feature_columns(df)
    
    X = df[numeric_cols + categorical_cols]
    y = df[LABEL_COL]
    
    # Split data (80/20)
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Build Pipeline
    print("Building pipeline...")
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    
    # Using 'saga' solver: efficient for large datasets and sparse inputs (from OneHot)
    # n_jobs=-1 uses all cores. max_iter increased for convergence.
    clf = LogisticRegression(
        solver='saga', 
        max_iter=100, 
        C=1.0, 
        random_state=42, 
        n_jobs=-1,
        verbose=1
    )
    
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', clf)
    ])
    
    # Train
    print("Training Logistic Regression...")
    pipeline.fit(X_train, y_train)
    
    # Evaluate
    print("Evaluating...")
    # predict_proba returns [prob_class_0, prob_class_1]
    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
    
    auc = roc_auc_score(y_test, y_pred_proba)
    ll = log_loss(y_test, y_pred_proba)
    
    metrics = {
        "AUC": auc,
        "logloss": ll
    }
    print(f"Metrics: {metrics}")
    
    # Save Model
    os.makedirs("models", exist_ok=True)
    model_path = os.path.join("models", "lr_pipeline.joblib")
    print(f"Saving pipeline to {model_path}...")
    joblib.dump(pipeline, model_path)
    
    # Save Metrics
    os.makedirs("reports", exist_ok=True)
    metrics_path = os.path.join("reports", "lr_metrics.json")
    print(f"Saving metrics to {metrics_path}...")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to csv data")
    parser.add_argument("--sample", type=int, default=200000, help="Number of rows to sample")
    
    args = parser.parse_args()
    
    train(args.data, args.sample)
