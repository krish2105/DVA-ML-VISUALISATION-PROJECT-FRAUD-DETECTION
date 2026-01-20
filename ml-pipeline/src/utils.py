"""
Utility functions for ML pipeline
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Any


def encode_categorical_features(df: pd.DataFrame, categorical_cols: List[str]) -> pd.DataFrame:
    """
    One-hot encode categorical features
    """
    return pd.get_dummies(df, columns=categorical_cols, drop_first=True)


def normalize_features(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    """
    Normalize features to zero mean and unit variance
    """
    df_norm = df.copy()
    for col in feature_cols:
        if col in df_norm.columns:
            mean_val = df_norm[col].mean()
            std_val = df_norm[col].std()
            if std_val > 0:
                df_norm[col] = (df_norm[col] - mean_val) / std_val
    return df_norm


def calculate_class_weights(y: pd.Series) -> Dict[int, float]:
    """
    Calculate class weights for imbalanced datasets
    """
    class_counts = y.value_counts()
    total = len(y)
    n_classes = len(class_counts)
    
    weights = {}
    for class_val, count in class_counts.items():
        weights[class_val] = total / (n_classes * count)
    
    return weights


def format_metrics_for_display(metrics: Dict[str, Any]) -> str:
    """
    Format metrics dictionary for console display
    """
    lines = []
    for key, value in metrics.items():
        if isinstance(value, float):
            lines.append(f"  {key}: {value:.4f}")
        elif isinstance(value, (int, str)):
            lines.append(f"  {key}: {value}")
    return "\n".join(lines)
