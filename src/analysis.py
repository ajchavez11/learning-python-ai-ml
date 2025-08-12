# src/analysis.py
import pandas as pd
import numpy as np
from typing import List, Dict

def summary_statistics(df: pd.DataFrame, cols: List[str] = None) -> pd.DataFrame:
    """Return descriptive stats (count, mean, std, min, 25/50/75 Quartile, max)"""
    if cols is None:
        cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return df[cols].describe().transpose()

def top_n_by_Column(df: pd.DataFrame, col: str, n: int = 10, agg: str = 'mean') -> pd.DataFrame:
    """Return top n groups by aggregation (default mean)."""
    if col not in df.columns:
        raise ValueError(f'{col} not in DataFrame')
    grouped = df.groupby('company').agg({col: agg}).sort_values(by=col, ascending=False)
    return grouped.head(n)

def correlation_with_target(df: pd.DataFrame, target: str = 'price') -> pd.DataFrame:
    """Return correlations of numeric features with the target sorted by abs value."""
    num = df.select_dtypes(include=[np.number])
    if target not in num.columns:
        raise ValueError('Target not available in numeric columns')
    corrs = num.corr()[target].drop(target)
    return corrs.reindex(corrs.abs().sort_values(ascending=False).index)
