"""
models/clustering.py
-------------------
Implements unsupervised clustering algorithms for financial transaction accounts
according to INT396 Unsupervised Learning Syllabus:
1. K-Means Clustering (with Elbow WCSS/Inertia and Silhouette evaluation)
2. K-Medoids Clustering (Partitioning Around Medoids with Euclidean, Manhattan, and Cosine metrics)
3. Hierarchical Agglomerative Clustering (Single, Complete, Average, and Ward linkage; Dendrogram)
4. DBSCAN (Density-Based Spatial Clustering of Applications with Noise; Core, Border, and Noise points)
5. Scaling Impact Comparison (Clustering before vs. after standardization)

Fraud labels (isFraud, isFlaggedFraud) are strictly excluded from all training.
"""

from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, pairwise_distances
from scipy.cluster.hierarchy import linkage


class PAMKMedoids:
    """
    Partitioning Around Medoids (PAM) K-Medoids Clustering implementation.
    
    Academic Concept:
    Unlike K-Means (which optimizes cluster centroids that are mathematical means and
    sensitive to outliers), K-Medoids restricts cluster centers to actual observed data
    points (medoids). It minimizes the sum of dissimilarities rather than squared Euclidean
    distances, making it significantly more robust against extreme monetary outliers.
    """
    def __init__(
        self,
        n_clusters: int = 4,
        metric: str = "euclidean",
        max_iter: int = 100,
        random_state: int = 42
    ):
        self.n_clusters = n_clusters
        self.metric = metric
        self.max_iter = max_iter
        self.random_state = random_state
        self.medoid_indices_: Optional[np.ndarray] = None
        self.cluster_centers_: Optional[np.ndarray] = None
        self.labels_: Optional[np.ndarray] = None
        self.inertia_: float = 0.0

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        n_samples = X.shape[0]
        rng = np.random.RandomState(self.random_state)
        
        # If n_samples is small, calculate full pairwise distance matrix
        D = pairwise_distances(X, metric=self.metric)
        
        # Initialize medoids randomly
        medoid_indices = rng.choice(n_samples, size=self.n_clusters, replace=False)
        labels = np.zeros(n_samples, dtype=int)
        
        for _ in range(self.max_iter):
            # Assignment step: assign each point to the closest medoid
            dist_to_medoids = D[:, medoid_indices]
            new_labels = np.argmin(dist_to_medoids, axis=1)
            
            # Update step: within each cluster, find the point that minimizes intra-cluster distance
            new_medoids = np.copy(medoid_indices)
            for c in range(self.n_clusters):
                cluster_members = np.where(new_labels == c)[0]
                if len(cluster_members) == 0:
                    continue
                sub_D = D[np.ix_(cluster_members, cluster_members)]
                best_medoid = cluster_members[np.argmin(sub_D.sum(axis=1))]
                new_medoids[c] = best_medoid
                
            # Convergence check
            if np.array_equal(np.sort(new_medoids), np.sort(medoid_indices)):
                labels = new_labels
                break
            medoid_indices = new_medoids
            labels = new_labels
            
        self.medoid_indices_ = medoid_indices
        self.cluster_centers_ = X[medoid_indices]
        self.labels_ = labels
        self.inertia_ = float(np.sum(np.min(D[:, medoid_indices], axis=1)))
        return labels


def compute_elbow_curve(
    X: np.ndarray,
    k_range: range = range(2, 9),
    random_state: int = 42
) -> Dict[str, List[float]]:
    """
    Compute Inertia (Within-Cluster Sum of Squares) and Silhouette Scores
    across a range of K values.
    """
    inertias = []
    silhouettes = []
    k_values = list(k_range)
    
    if len(X) > 2000:
        np.random.seed(random_state)
        idx = np.random.choice(len(X), size=2000, replace=False)
        X_eval = X[idx]
    else:
        X_eval = X
        
    for k in k_values:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=random_state)
        labels = km.fit_predict(X_eval)
        inertias.append(float(km.inertia_))
        
        if len(set(labels)) > 1:
            sil = float(silhouette_score(X_eval, labels, sample_size=min(800, len(X_eval))))
            silhouettes.append(round(sil, 4))
        else:
            silhouettes.append(0.0)
            
    return {
        "k_values": k_values,
        "inertias": inertias,
        "silhouettes": silhouettes
    }


def run_kmeans(
    X: np.ndarray,
    n_clusters: int = 4,
    random_state: int = 42
) -> Dict[str, Any]:
    """Execute K-Means Clustering on normalized account features."""
    km = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=random_state)
    labels = km.fit_predict(X)
    
    cluster_counts = pd.Series(labels).value_counts().to_dict()
    total_samples = len(X)
    
    # Flag minority clusters (< 3% population) as anomaly candidates
    minority_clusters = [c for c, count in cluster_counts.items() if (count / total_samples) < 0.03]
    anomaly_flags = np.array([-1 if lbl in minority_clusters else 1 for lbl in labels])
    
    return {
        "labels": labels,
        "centroids": km.cluster_centers_,
        "inertia": float(km.inertia_),
        "cluster_counts": cluster_counts,
        "minority_clusters": minority_clusters,
        "anomaly_flags": anomaly_flags,
        "model": km
    }


def run_kmedoids(
    X: np.ndarray,
    n_clusters: int = 4,
    metric: str = "euclidean",
    sample_limit: int = 2000,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Execute K-Medoids Clustering using PAM (Partitioning Around Medoids).
    Supports Euclidean, Manhattan, and Cosine distance metrics.
    """
    N = len(X)
    if N > sample_limit:
        np.random.seed(random_state)
        sub_indices = np.random.choice(N, size=sample_limit, replace=False)
        X_fit = X[sub_indices]
        sampled = True
    else:
        sub_indices = np.arange(N)
        X_fit = X
        sampled = False

    kmed = PAMKMedoids(n_clusters=n_clusters, metric=metric, random_state=random_state)
    sub_labels = kmed.fit_predict(X_fit)

    if sampled:
        # Nearest medoid assignment for remaining points
        full_labels = np.full(N, -1, dtype=int)
        full_labels[sub_indices] = sub_labels
        # Assign unsampled points to nearest medoid
        dist_all = pairwise_distances(X, kmed.cluster_centers_, metric=metric)
        full_labels = np.argmin(dist_all, axis=1)
    else:
        full_labels = sub_labels

    cluster_counts = pd.Series(full_labels).value_counts().to_dict()
    minority_clusters = [c for c, count in cluster_counts.items() if (count / len(X)) < 0.03]
    anomaly_flags = np.array([-1 if lbl in minority_clusters else 1 for lbl in full_labels])

    return {
        "labels": full_labels,
        "medoids": kmed.cluster_centers_,
        "medoid_indices": kmed.medoid_indices_,
        "inertia": kmed.inertia_,
        "metric": metric,
        "cluster_counts": cluster_counts,
        "minority_clusters": minority_clusters,
        "anomaly_flags": anomaly_flags,
        "sampled": sampled,
        "model": kmed
    }


def run_dbscan(
    X: np.ndarray,
    eps: float = 1.2,
    min_samples: int = 5
) -> Dict[str, Any]:
    """Execute DBSCAN with Core, Border, and Noise classification."""
    db = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
    labels = db.fit_predict(X)
    
    core_sample_indices = set(db.core_sample_indices_)
    total_samples = len(X)
    
    point_types = []
    for i in range(total_samples):
        if i in core_sample_indices:
            point_types.append("Core")
        elif labels[i] == -1:
            point_types.append("Noise (Anomaly)")
        else:
            point_types.append("Border")
            
    point_types = np.array(point_types)
    noise_count = int(np.sum(labels == -1))
    core_count = len(core_sample_indices)
    border_count = total_samples - noise_count - core_count
    unique_clusters = set(labels) - {-1}
    num_clusters = len(unique_clusters)
    
    anomaly_flags = np.array([-1 if lbl == -1 else 1 for lbl in labels])
    
    return {
        "labels": labels,
        "num_clusters": num_clusters,
        "noise_count": noise_count,
        "noise_pct": round((noise_count / total_samples) * 100, 2),
        "core_count": core_count,
        "border_count": border_count,
        "point_types": point_types,
        "anomaly_flags": anomaly_flags,
        "eps": eps,
        "min_samples": min_samples,
        "model": db
    }


def run_hierarchical(
    X: np.ndarray,
    n_clusters: int = 4,
    linkage_method: str = "ward",
    sample_limit: int = 2000,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Execute Agglomerative Hierarchical Clustering.
    Supported linkages: 'ward', 'complete', 'average', 'single'.
    """
    N = len(X)
    if N > sample_limit:
        np.random.seed(random_state)
        sub_indices = np.random.choice(N, size=sample_limit, replace=False)
        X_fit = X[sub_indices]
        sampled = True
    else:
        sub_indices = np.arange(N)
        X_fit = X
        sampled = False
        
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage_method)
    sub_labels = model.fit_predict(X_fit)
    
    if sampled:
        full_labels = np.full(N, -1, dtype=int)
        full_labels[sub_indices] = sub_labels
    else:
        full_labels = sub_labels
        
    cluster_counts = pd.Series(sub_labels).value_counts().to_dict()
    minority_clusters = [c for c, count in cluster_counts.items() if (count / len(X_fit)) < 0.03]
    anomaly_flags = np.array([-1 if lbl in minority_clusters else 1 for lbl in full_labels])
    
    return {
        "labels": full_labels,
        "sub_labels": sub_labels,
        "sub_indices": sub_indices,
        "num_clusters": n_clusters,
        "linkage": linkage_method,
        "cluster_counts": cluster_counts,
        "minority_clusters": minority_clusters,
        "anomaly_flags": anomaly_flags,
        "sampled": sampled,
        "model": model
    }


def compute_hierarchical_linkage(
    X: np.ndarray,
    method: str = "ward",
    sample_size: int = 120,
    random_state: int = 42
) -> np.ndarray:
    """Compute linkage matrix for dendrogram visualization on a representative sample."""
    if len(X) > sample_size:
        np.random.seed(random_state)
        sample_idx = np.random.choice(len(X), size=sample_size, replace=False)
        X_sample = X[sample_idx]
    else:
        X_sample = X
        
    return linkage(X_sample, method=method)


def compare_scaling_effect(
    raw_X: np.ndarray,
    scaled_X: np.ndarray,
    n_clusters: int = 4,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Compare K-Means clustering before and after StandardScaler normalization.
    
    Syllabus Concept:
    Without scaling, monetary amounts (values up to millions) dwarf transaction frequency (1 to 20),
    causing distance metrics to collapse onto the amount axis alone. Scaling balances all features.
    """
    # 1. Unscaled K-Means
    km_unscaled = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=random_state)
    labels_unscaled = km_unscaled.fit_predict(raw_X)
    sil_unscaled = float(silhouette_score(raw_X, labels_unscaled, sample_size=min(1000, len(raw_X))))
    dbi_unscaled = float(davies_bouldin_score(raw_X, labels_unscaled))
    
    # 2. Scaled K-Means
    km_scaled = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=random_state)
    labels_scaled = km_scaled.fit_predict(scaled_X)
    sil_scaled = float(silhouette_score(scaled_X, labels_scaled, sample_size=min(1000, len(scaled_X))))
    dbi_scaled = float(davies_bouldin_score(scaled_X, labels_scaled))
    
    return {
        "unscaled": {
            "labels": labels_unscaled,
            "inertia": float(km_unscaled.inertia_),
            "silhouette": round(sil_unscaled, 4),
            "davies_bouldin": round(dbi_unscaled, 4),
            "cluster_counts": pd.Series(labels_unscaled).value_counts().to_dict()
        },
        "scaled": {
            "labels": labels_scaled,
            "inertia": float(km_scaled.inertia_),
            "silhouette": round(sil_scaled, 4),
            "davies_bouldin": round(dbi_scaled, 4),
            "cluster_counts": pd.Series(labels_scaled).value_counts().to_dict()
        }
    }
