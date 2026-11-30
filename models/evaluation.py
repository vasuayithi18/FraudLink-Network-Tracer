"""
models/evaluation.py
--------------------
Evaluation and benchmarking module for unsupervised clustering and anomaly models
according to INT396 Unsupervised Learning Syllabus:
1. Clustering Validation Metrics:
   - Silhouette Score: [-1, +1]. Higher is better. Measures cluster cohesion and separation.
   - Davies-Bouldin Index: [0, +inf]. Lower is better. Ratio of within-cluster scatter to separation.
   - Calinski-Harabasz Index: [0, +inf]. Higher is better. Ratio of between-cluster dispersion to within-cluster.
2. Stability Analysis:
   - Evaluates algorithm robustness against initialization noise and sample variations over repeated runs.
3. Comparative Benchmarking:
   - Unified comparison table across all 4 clustering models (K-Means, K-Medoids, Hierarchical, DBSCAN)
     and 2 anomaly detectors (Isolation Forest, LOF).
4. Academic Context:
   - Strictly unsupervised: Ground truth labels (if present) are used ONLY for optional external validation.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)
from sklearn.cluster import KMeans


def evaluate_clusters(
    X: np.ndarray,
    labels: np.ndarray,
    model_name: str = "Clustering Model"
) -> Dict[str, Any]:
    """Compute intrinsic unsupervised clustering metrics."""
    unique_labels = set(labels) - {-1}
    num_clusters = len(unique_labels)
    total_samples = len(X)
    
    if num_clusters < 2:
        return {
            "model_name": model_name,
            "num_clusters": num_clusters,
            "silhouette_score": None,
            "davies_bouldin_index": None,
            "calinski_harabasz_score": None,
            "valid_evaluation": False,
            "note": "Requires at least 2 distinct clusters for evaluation."
        }
        
    mask = labels != -1
    X_valid = X[mask]
    labels_valid = labels[mask]
    
    sample_size = 1500 if len(X_valid) > 2000 else None
    sil = float(silhouette_score(X_valid, labels_valid, sample_size=sample_size))
    dbi = float(davies_bouldin_score(X_valid, labels_valid))
    chi = float(calinski_harabasz_score(X_valid, labels_valid))
    
    return {
        "model_name": model_name,
        "num_clusters": num_clusters,
        "silhouette_score": round(sil, 4),
        "davies_bouldin_index": round(dbi, 4),
        "calinski_harabasz_score": round(chi, 2),
        "valid_evaluation": True
    }


def run_clustering_stability_analysis(
    X: np.ndarray,
    k: int = 4,
    n_runs: int = 5,
    sample_ratio: float = 0.85
) -> Dict[str, Any]:
    """
    Perform stability analysis of K-Means clustering across multiple runs with subsampling.
    
    Syllabus Concept:
    A robust clustering model produces consistent cluster assignments and quality metrics
    even when evaluated across perturbed subsamples or different random initializations.
    High standard deviation indicates sensitivity to outliers or non-spherical clusters.
    """
    inertias = []
    silhouettes = []
    dbis = []
    
    N = len(X)
    sub_size = int(N * sample_ratio)
    
    for seed in range(n_runs):
        rng = np.random.RandomState(42 + seed * 7)
        idx = rng.choice(N, size=sub_size, replace=False)
        X_sub = X[idx]
        
        km = KMeans(n_clusters=k, init="k-means++", n_init=5, random_state=seed)
        labels = km.fit_predict(X_sub)
        
        inertias.append(float(km.inertia_))
        sil = float(silhouette_score(X_sub, labels, sample_size=min(600, len(X_sub))))
        silhouettes.append(sil)
        dbi = float(davies_bouldin_score(X_sub, labels))
        dbis.append(dbi)
        
    return {
        "n_runs": n_runs,
        "k": k,
        "mean_silhouette": round(float(np.mean(silhouettes)), 4),
        "std_silhouette": round(float(np.std(silhouettes)), 4),
        "mean_dbi": round(float(np.mean(dbis)), 4),
        "std_dbi": round(float(np.std(dbis)), 4),
        "mean_inertia": round(float(np.mean(inertias)), 2),
        "std_inertia": round(float(np.std(inertias)), 2),
        "stability_level": "High" if np.std(silhouettes) < 0.03 else ("Moderate" if np.std(silhouettes) < 0.08 else "Low")
    }


def compare_all_models(
    X: np.ndarray,
    model_results: Dict[str, Dict[str, Any]]
) -> pd.DataFrame:
    """Generate a master comparative benchmarking table across all algorithms."""
    rows = []
    total_accounts = len(X)
    
    for name, res in model_results.items():
        anomaly_flags = res.get("anomaly_flags")
        if anomaly_flags is None:
            anomaly_flags = res.get("flags")
        if anomaly_flags is None:
            continue
            
        outliers_detected = int(np.sum(anomaly_flags == -1))
        outlier_pct = round((outliers_detected / total_accounts) * 100, 2)
        
        labels = res.get("labels")
        if labels is not None:
            cluster_eval = evaluate_clusters(X, labels, model_name=name)
            sil = cluster_eval.get("silhouette_score")
            dbi = cluster_eval.get("davies_bouldin_index")
            chi = cluster_eval.get("calinski_harabasz_score")
            n_clusters = cluster_eval.get("num_clusters", "-")
        else:
            # For anomaly detectors (Isolation Forest, LOF)
            binary_labels = np.array([1 if f == -1 else 0 for f in anomaly_flags])
            if len(set(binary_labels)) > 1:
                sil = round(float(silhouette_score(X, binary_labels, sample_size=min(1200, total_accounts))), 4)
                dbi = round(float(davies_bouldin_score(X, binary_labels)), 4)
                chi = round(float(calinski_harabasz_score(X, binary_labels)), 2)
            else:
                sil, dbi, chi = None, None, None
            n_clusters = 2
            
        row = {
            "Algorithm": name,
            "Paradigm": "Clustering" if any(c in name for c in ["K-Means", "K-Medoids", "DBSCAN", "Hierarchical"]) else "Anomaly Detection",
            "Clusters": n_clusters,
            "Flagged Candidates": outliers_detected,
            "Outlier Rate (%)": outlier_pct,
            "Silhouette Score": sil if sil is not None else "N/A",
            "Davies-Bouldin": dbi if dbi is not None else "N/A",
            "Calinski-Harabasz": chi if chi is not None else "N/A"
        }
        rows.append(row)
        
    return pd.DataFrame(rows)
