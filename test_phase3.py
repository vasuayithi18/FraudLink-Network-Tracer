"""
test_phase3.py
--------------
Comprehensive verification script for Phase 3 (Clustering & Evaluation):
1. Loads dataset and extracts account features.
2. Standardizes features with StandardScaler.
3. Tests Distance Metrics (Euclidean, Manhattan, Cosine).
4. Tests Scaling Effect Comparison (Unscaled vs. Scaled K-Means).
5. Tests K-Means Clustering & Elbow method.
6. Tests K-Medoids Clustering (PAM) with different distance metrics.
7. Tests Hierarchical Clustering across linkages (Ward, Complete, Average, Single).
8. Tests DBSCAN (Core, Border, Noise detection).
9. Tests Isolation Forest (Anomaly scoring).
10. Tests Local Outlier Factor (LOF).
11. Tests Clustering Stability Analysis.
12. Tests Model Evaluation (Silhouette, Davies-Bouldin, Calinski-Harabasz).
"""

import os
import sys
import numpy as np
import pandas as pd

from preprocessing.loader import load_dataset, clean_dataset
from preprocessing.feature_engineering import extract_account_features, get_feature_names
from preprocessing.scaler import scale_features, compute_sample_distance_metrics

from models.clustering import (
    compute_elbow_curve, run_kmeans, run_kmedoids, run_dbscan,
    run_hierarchical, compute_hierarchical_linkage, compare_scaling_effect
)
from models.anomaly import run_isolation_forest, run_lof, explain_account_anomaly
from models.evaluation import evaluate_clusters, compare_all_models, run_clustering_stability_analysis


def run_phase3_verification():
    print("==================================================")
    print("      INT396 UNSUPERVISED LEARNING - PHASE 3 TEST ")
    print("==================================================\n")
    
    # 1. Load Data & Prepare Scaled Account Profiles
    csv_path = "data/paysim_sample.csv"
    if not os.path.exists(csv_path):
        csv_path = "data/transactions.csv"
        
    print(f"[Step 1] Loading data from '{csv_path}'...")
    df_raw = load_dataset(csv_path, sample_size=3000)
    df_clean, _ = clean_dataset(df_raw)
    
    print("[Step 2] Engineering account-level features...")
    features_df, ground_truth = extract_account_features(df_clean)
    feature_cols = get_feature_names()
    scaled_df, scaler = scale_features(features_df, feature_cols)
    X = scaled_df.values
    raw_X = features_df[feature_cols].values
    print(f"  ✓ Prepared feature matrix: {X.shape[0]} accounts, {X.shape[1]} features.\n")
    
    # 2. Test Distance Metrics
    print("[Step 3] Testing Distance Metrics (Euclidean, Manhattan, Cosine)...")
    dist_metrics = compute_sample_distance_metrics(X[0], X[1])
    assert "euclidean_distance" in dist_metrics
    assert "manhattan_distance" in dist_metrics
    assert "cosine_similarity" in dist_metrics
    print(f"  ✓ Euclidean: {dist_metrics['euclidean_distance']:.4f}, Manhattan: {dist_metrics['manhattan_distance']:.4f}, Cosine: {dist_metrics['cosine_similarity']:.4f}\n")
    
    # 3. Test Scaling Effect
    print("[Step 4] Testing Scaling Effect Comparison (Before vs. After)...")
    scale_cmp = compare_scaling_effect(raw_X, X, n_clusters=3)
    assert scale_cmp["unscaled"]["inertia"] > scale_cmp["scaled"]["inertia"]
    print(f"  ✓ Unscaled Inertia: {scale_cmp['unscaled']['inertia']:,.0f} vs. Scaled Inertia: {scale_cmp['scaled']['inertia']:.2f}\n")
    
    # 4. Test K-Means & Elbow Curve
    print("[Step 5] Testing K-Means Clustering & Elbow Analysis...")
    elbow_data = compute_elbow_curve(X, k_range=range(2, 5))
    assert len(elbow_data["k_values"]) == 3
    km_res = run_kmeans(X, n_clusters=4)
    assert len(km_res["labels"]) == len(X)
    print(f"  ✓ K-Means fitted: Inertia = {km_res['inertia']:.2f}, Silhouette = {elbow_data['silhouettes']}\n")
    
    # 5. Test K-Medoids
    print("[Step 6] Testing K-Medoids Clustering (PAM)...")
    kmed_res = run_kmedoids(X, n_clusters=3, metric="euclidean")
    assert len(kmed_res["labels"]) == len(X)
    assert len(kmed_res["medoid_indices"]) == 3
    print(f"  ✓ K-Medoids fitted: Dissimilarity = {kmed_res['inertia']:.2f}, Medoids: {kmed_res['medoid_indices']}\n")
    
    # 6. Test DBSCAN
    print("[Step 7] Testing DBSCAN Density Clustering...")
    db_res = run_dbscan(X, eps=1.5, min_samples=5)
    assert len(db_res["labels"]) == len(X)
    print(f"  ✓ DBSCAN clusters: {db_res['num_clusters']}, Noise count: {db_res['noise_count']}, Core count: {db_res['core_count']}\n")
    
    # 7. Test Hierarchical Clustering across Linkages
    print("[Step 8] Testing Hierarchical Clustering across Linkages...")
    for link in ["ward", "complete", "average", "single"]:
        hac_res = run_hierarchical(X, n_clusters=3, linkage_method=link, sample_limit=1000)
        assert len(hac_res["labels"]) == len(X)
        print(f"  ✓ Linkage '{link}': {hac_res['num_clusters']} clusters")
    linkage_mat = compute_hierarchical_linkage(X, method="ward", sample_size=80)
    assert linkage_mat.shape[0] == 79
    print(f"  ✓ Computed linkage matrix shape: {linkage_mat.shape}\n")
    
    # 8. Test Isolation Forest & LOF
    print("[Step 9] Testing Anomaly Detection (iForest & LOF)...")
    iso_res = run_isolation_forest(X, contamination=0.03)
    lof_res = run_lof(X, contamination=0.03)
    assert len(iso_res["flags"]) == len(X)
    assert len(lof_res["flags"]) == len(X)
    print(f"  ✓ iForest outliers: {iso_res['outlier_count']} ({iso_res['outlier_pct']}%)")
    print(f"  ✓ LOF outliers: {lof_res['outlier_count']} ({lof_res['outlier_pct']}%)")
    
    # Test Explainability
    flagged_id = scaled_df.index[iso_res["flags"] == -1][0]
    exps = explain_account_anomaly(scaled_df, features_df, flagged_id)
    assert len(exps) > 0
    print(f"  ✓ Explained anomaly for '{flagged_id}': Top feature '{exps[0]['feature']}' (Z={exps[0]['z_score']})\n")
    
    # 9. Test Stability Analysis
    print("[Step 10] Testing Clustering Stability Analysis...")
    stab = run_clustering_stability_analysis(X, k=3, n_runs=3)
    assert "mean_silhouette" in stab
    print(f"  ✓ Stability (3 runs): Mean Sil = {stab['mean_silhouette']:.4f} ± {stab['std_silhouette']:.4f}, Level: {stab['stability_level']}\n")
    
    # 10. Test Comparative Benchmarking Table
    print("[Step 11] Testing Master Comparison Table...")
    models_dict = {
        "K-Means": km_res,
        "K-Medoids": kmed_res,
        "Hierarchical": hac_res,
        "DBSCAN": db_res,
        "Isolation Forest": iso_res,
        "Local Outlier Factor": lof_res
    }
    comp_df = compare_all_models(X, models_dict)
    assert len(comp_df) == 6
    print(f"  ✓ Master Comparison Table:\n{comp_df[['Algorithm', 'Paradigm', 'Clusters', 'Flagged Candidates', 'Silhouette Score']]}\n")
    
    print("==================================================")
    print("   ALL PHASE 3 VERIFICATION TESTS PASSED! ✓       ")
    print("==================================================")


def test_phase3_pipeline():
    run_phase3_verification()


if __name__ == "__main__":
    run_phase3_verification()
