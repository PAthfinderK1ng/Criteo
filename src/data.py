import argparse
import pandas as pd
import numpy as np
import sys
from src.config import ALL_COLUMNS, NUMERICAL_FEATURES, CATEGORICAL_FEATURES, LABEL_COL


def load_data(path, sample=None):
    """
    Load data from csv with column names.
    Enforces numeric types for label and numerical features.
    """
    try:
        # low_memory=False prevents DtypeWarning on large mixed-type files
        df = pd.read_csv(
            path, 
            sep=',', 
            nrows=sample,
            header=None,
            names=ALL_COLUMNS,
            low_memory=False
        )
        
        # 1. Clean Label: Force to numeric, coerce errors (like 'target' header) to NaN
        df[LABEL_COL] = pd.to_numeric(df[LABEL_COL], errors='coerce')
        
        # 2. Clean Numerical Features: Force to numeric, coerce errors to NaN
        # This fixes issues where 'I1' might be read as object due to dirty data
        for col in NUMERICAL_FEATURES:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
        return df
    except Exception as e:
        print(f"Error reading file: {e}")
        sys.exit(1)

def analyze_data(df):
    """
    Perform and print robust analysis on the dataframe.
    """
    # 1. Shape
    rows, cols = df.shape
    print(f"1) Data Shape: rows={rows}, cols={cols}")
    print("-" * 30)

    # Debug: Print dtypes of numerical features to ensure they are float/int
    print("   [Debug] Numerical Feature Dtypes:")
    print(df[NUMERICAL_FEATURES].dtypes.value_counts())
    print("-" * 30)

    # 2. Label distribution (Dropping NaNs ensures clean stats)
    print("2) Label Distribution:")
    valid_labels = df[LABEL_COL].dropna()
    if not valid_labels.empty:
        print(f"   Unique labels (first 5): {valid_labels.unique()[:5]}")
        label_counts = valid_labels.value_counts(normalize=True)
        print(label_counts)
    else:
        print("   [Warning] No valid labels found (all NaNs).")
    print("-" * 30)

    # 3. Missing rates
    print("3) Missing Rates:")
    print("   [Numerical Features]")
    num_missing = df[NUMERICAL_FEATURES].isnull().mean()
    print(num_missing)
    
    print("\n   [Categorical Features]")
    cat_missing = df[CATEGORICAL_FEATURES].isnull().mean()
    print(cat_missing)
    print("-" * 30)

    # 4. Numerical Stats
    print("4) Numerical Features Statistics (mean/std/min/max):")
    # Describe automatically ignores NaNs
    stats = df[NUMERICAL_FEATURES].describe().T[['mean', 'std', 'min', 'max']]
    print(stats)
    print("-" * 30)

def main():
    parser = argparse.ArgumentParser(description="Analyze Criteo Dataset")
    parser.add_argument('--path', type=str, required=True, help='Path to dataset file')
    parser.add_argument('--sample', type=int, default=None, help='Number of rows to sample (default: all)')
    
    args = parser.parse_args()
    
    print(f"Loading data from {args.path}...")
    if args.sample:
        print(f"Sampling first {args.sample} rows.")
        
    df = load_data(args.path, args.sample)
    analyze_data(df)

if __name__ == "__main__":
    main()
