#  src/model.py
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import numpy as np
import pandas as pd
from typing import Tuple, List

def prepare_features(df: pd.DataFrame, target_col: str = 'price') -> Tuple[pd.DataFrame, pd.Series, List[str], List[str]]:
    """Return x, y, numeric_cols, categorical_cols"""
    df = df.copy()
    # drop identifier columns we will NOT use as features
    drop_cols = ['car_name']
    for c in drop_cols:
        if c in df.columns:
            df = df.drop(columns=[c])

    y = df[target_col]
    X = df.drop(columns=[target_col])

    # choose categorical and numeric columns
    categorical_cols = X.select_dtypes(include=['string', 'object']).columns.tolist()
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    return X, y, numeric_cols, categorical_cols

def build_preprocessor(numeric_cols: list, categorical_cols: list) -> ColumnTransformer:
    """Imputer + scaler for numeric, imputer + onehot for categorical"""
    numeric_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse=False))
    ])
    preprocessor = ColumnTransformer([
        ('num', numeric_pipeline, numeric_cols),
        ('cat', categorical_pipeline, categorical_cols)
    ])
    return preprocessor

def train_and_evaluate(df: pd.DataFrame, model_type: str = 'random_forest', test_size: float = 0.2, random_state: int = 42) -> Tuple[Pipeline, dict]:
    """Train a pipeline and return the fitted pipeline and metrics."""
    X, y, numeric_cols, categorical_cols = prepare_features(df)
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    if model_type =='linear':
        model = LinearRegression()
    else:
        model = RandomForestRegressor(n_estimators=100, random_state=random_state, n_jobs=-1)

    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', model)
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    metrics = {
        'rmse': mean_squared_error(y_test, y_pred, squared=False),
        'mae': mean_absolute_error(y_test, y_pred),
        'r2': r2_score(y_test, y_pred)
    }

    # cross-validates score for more robust estimate
    cv_scores = cross_val_score(pipe, X, y, cv=5, scoring='r2')
    metrics['cv_r2_mean'] = float(np.mean(cv_scores))
    metrics['cv_r2_std'] = float(np.std(cv_scores))

    return pipe, metrics

def save_pipeline(pipeline: Pipeline, path: str):
    joblib.dump(pipeline, path)

def load_pipeline(path: str) -> Pipeline:
    return joblib.load(path)