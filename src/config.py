import os

DATA_DIR = "data"
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")

NUMERICAL_FEATURES = [f'I{i}' for i in range(1, 14)]
CATEGORICAL_FEATURES = [f'C{i}' for i in range(1, 27)]
LABEL_COL = 'label'
ALL_COLUMNS = [LABEL_COL] + NUMERICAL_FEATURES + CATEGORICAL_FEATURES
