"""
models/anomaly.py
-----------------
Implements dedicated unsupervised anomaly detection algorithms according to INT396 syllabus:
1. Isolation Forest (iForest):
   Isolates anomalies by randomly selecting a feature and split value.
   Anomalies (rare, extreme feature values) have noticeably shorter paths in the trees.
2. Local Outlier Factor (LOF):
   Measures the local deviation of density of a given account with respect to its
   k-nearest neighbors. Accounts that have substantially lower density than their
   neighbors are flagged as outliers.
3. Feature-level Explainability:
   Identifies the top contributing features (z-score deviations) explaining why a specific
   account was flagged by the unsupervised models.

Both models return:
- anomaly_flags: -1 for outlier/anomaly candidate, 1 for inlier/normal
- anomaly_scores: continuous score normalized between 0.0 (safely normal) to 1.0 (most suspicious)
"""

from typing import Dict, Any, Tuple, List, Optional
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor


def run_isolation_forest(
    X: np.ndarray,
    contamination: float = 0.03,
    n_estimators: int = 150,
    random_state: int = 42
) -> Dict[str, Any]:
    """Execute Isolation Forest on standardized account features."""
    iso = IsolationForest(
        contamination=contamination,
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1
    )
    
    # Flags: -1 for anomaly, 1 for normal
    flags = iso.fit_predict(X)
    raw_scores = iso.decision_function(X)
    
    # Normalize score: 1.0 = most anomalous, 0.0 = completely normal
    min_val, max_val = raw_scores.min(), raw_scores.max()
    if max_val > min_val:
        norm_scores = 1.0 - (raw_scores - min_val) / (max_val - min_val)
    else:
        norm_scores = np.zeros_like(raw_scores)
        
    outlier_count = int(np.sum(flags == -1))
    total_samples = len(X)
    
    return {
        "flags": flags,
        "scores": np.round(norm_scores, 4),
        "raw_scores": raw_scores,
        "outlier_count": outlier_count,
        "outlier_pct": round((outlier_count / total_samples) * 100, 2),
        "contamination": contamination,
        "model": iso
    }


def run_lof(
    X: np.ndarray,
    n_neighbors: int = 20,
    contamination: float = 0.03
) -> Dict[str, Any]:
    """Execute Local Outlier Factor (LOF) on standardized account features."""
    lof = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        contamination=contamination,
        n_jobs=-1
    )
    
    flags = lof.fit_predict(X)
    raw_factors = lof.negative_outlier_factor_
    
    # Normalize score: 1.0 = most anomalous, 0.0 = normal
    min_val, max_val = raw_factors.min(), raw_factors.max()
    if max_val > min_val:
        norm_scores = 1.0 - (raw_factors - min_val) / (max_val - min_val)
    else:
        norm_scores = np.zeros_like(raw_factors)
        
    outlier_count = int(np.sum(flags == -1))
    total_samples = len(X)
    
    return {
        "flags": flags,
        "scores": np.round(norm_scores, 4),
        "raw_factors": raw_factors,
        "outlier_count": outlier_count,
        "outlier_pct": round((outlier_count / total_samples) * 100, 2),
        "n_neighbors": n_neighbors,
        "contamination": contamination,
        "model": lof
    }


def explain_account_anomaly(
    scaled_df: pd.DataFrame,
    raw_features_df: pd.DataFrame,
    account_id: str,
    top_k: int = 4
) -> List[Dict[str, Any]]:
    """
    Explain why a specific account was flagged as an anomaly.
    Computes absolute z-score deviations against the population mean and returns
    the top contributing features with human-readable interpretations.
    """
    if account_id not in scaled_df.index:
        return []
        
    account_scaled = scaled_df.loc[account_id]
    account_raw = raw_features_df.loc[account_id] if account_id in raw_features_df.index else None
    
    # Sort features by absolute z-score deviation from 0.0
    abs_deviations = account_scaled.abs().sort_values(ascending=False)
    
    explanations = []
    for feature_name, z_val in abs_deviations.head(top_k).items():
        raw_val = account_raw[feature_name] if account_raw is not None and feature_name in account_raw else "N/A"
        
        # Human-readable label
        direction = "Significantly Higher" if account_scaled[feature_name] > 0 else "Significantly Lower"
        
        explanations.append({
            "feature": feature_name,
            "z_score": round(float(account_scaled[feature_name]), 2),
            "raw_value": round(float(raw_val), 2) if isinstance(raw_val, (int, float, np.number)) else str(raw_val),
            "deviation": direction,
            "interpretation": f"{direction} than population average (|Z| = {abs(z_val):.2f})"
        })
        
    return explanations
