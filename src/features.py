from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

def get_feature_columns(df):
    """
    Automatically identify numerical and categorical columns.
    Assumes columns starting with 'I' are numerical and 'C' are categorical.
    """
    numeric_cols = [c for c in df.columns if c.startswith('I')]
    categorical_cols = [c for c in df.columns if c.startswith('C')]
    return numeric_cols, categorical_cols

def build_preprocessor(numeric_cols, categorical_cols):
    """
    Build a ColumnTransformer for preprocessing using sklearn pipelines.
    
    Args:
        numeric_cols: List of numerical column names
        categorical_cols: List of categorical column names
        
    Returns:
        sklearn.compose.ColumnTransformer
    """
    
    # Numerical Process:
    # 1. Fill missing values with median (robust to outliers).
    # 2. StandarScale (mean=0, std=1): Important for Linear Models (LR) to converge faster 
    #    and interpret weights correctly. with_mean=True is fine as numerical features 
    #    are few (13) and dense after imputation.
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler(with_mean=True)) 
    ])

    # Categorical Process:
    # 1. Fill missing values with most_frequent.
    # 2. OneHotEncoder:
    #    - handle_unknown='ignore': Crucial for production to handle unseen categories.
    #    - min_frequency=10: Groups rare categories into "infrequent_sklearn", reducing 
    #      dimensionality and noise (optional but recommended).
    #    - sparse_output=True: Default, efficient memory usage.
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', min_frequency=10))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols)
        ],
        verbose_feature_names_out=False
    )

    return preprocessor
