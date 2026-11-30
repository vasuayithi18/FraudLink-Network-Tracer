"""
preprocessing/scaler.py
-----------------------
Standardizes extracted features using scikit-learn's StandardScaler and provides
academic distance metric computations according to INT396 syllabus:
1. StandardScaler normalization (zero mean, unit variance)
2. Distance Metrics:
   - Euclidean Distance: d(p, q) = sqrt(sum((pi - qi)^2))
   - Manhattan Distance: d(p, q) = sum(|pi - qi|)
   - Cosine Similarity: S_C(A, B) = (A . B) / (||A|| * ||B||)
3. Scaling Impact Analysis: Demonstrates the distortion caused by unscaled monetary scales.
"""

from typing import Tuple, List, Optional, Dict, Any
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import euclidean, cityblock, cosine


def scale_features(
    features_df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, StandardScaler]:
    """
    Standardize features to zero mean and unit variance.
    
    Parameters:
    -----------
    features_df : pd.DataFrame
        DataFrame containing raw engineered features.
    feature_cols : list of str, optional
        Subset of columns to scale. If None, all numeric columns are scaled.
        
    Returns:
    --------
    Tuple[pd.DataFrame, StandardScaler]
        - scaled_df: DataFrame with standardized numeric columns, preserving index.
        - scaler: Fitted StandardScaler instance.
    """
    df_to_scale = features_df.copy()
    
    if feature_cols is None:
        feature_cols = [c for c in df_to_scale.columns if pd.api.types.is_numeric_dtype(df_to_scale[c])]
        
    # Replace any infinite values with NaN then fill with median
    clean_matrix = df_to_scale[feature_cols].replace([np.inf, -np.inf], np.nan)
    clean_matrix = clean_matrix.fillna(clean_matrix.median())
    
    scaler = StandardScaler()
    scaled_values = scaler.fit_transform(clean_matrix)
    
    scaled_df = pd.DataFrame(
        scaled_values,
        index=features_df.index,
        columns=feature_cols
    )
    
    return scaled_df, scaler


def compute_sample_distance_metrics(
    u: np.ndarray,
    v: np.ndarray
) -> Dict[str, float]:
    """
    Compute Euclidean, Manhattan, and Cosine similarity/distance between two vectors.
    
    Syllabus Concepts:
    - Euclidean (L2 Norm): Straight-line distance. Sensitive to large coordinate differences.
    - Manhattan (L1 Norm / City Block): Sum of absolute differences. Robust against extreme outliers.
    - Cosine Similarity: Dot product normalized by magnitudes. Focuses on directional alignment.
    """
    u_clean = np.nan_to_num(u, nan=0.0)
    v_clean = np.nan_to_num(v, nan=0.0)
    
    d_euclidean = float(euclidean(u_clean, v_clean))
    d_manhattan = float(cityblock(u_clean, v_clean))
    
    # Cosine distance = 1 - cosine_similarity
    d_cosine = float(cosine(u_clean, v_clean))
    sim_cosine = float(1.0 - d_cosine)
    
    return {
        "euclidean_distance": round(d_euclidean, 4),
        "manhattan_distance": round(d_manhattan, 4),
        "cosine_similarity": round(sim_cosine, 4),
        "cosine_distance": round(d_cosine, 4)
    }
