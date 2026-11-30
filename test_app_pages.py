"""
test_app_pages.py
-----------------
Automated test suite verifying the complete 6-section academic pipeline backing the Streamlit application:
1. Overview: Data loading, cleaning audit, executive summaries.
2. Data Preprocessing: Distance metrics (Euclidean, Manhattan, Cosine), StandardScaler, and Scaling Impact.
3. Clustering Analysis: K-Means, K-Medoids (PAM), Hierarchical (Ward/Complete/Average/Single), DBSCAN, Elbow, Dendrogram.
4. Dimensionality Reduction: PCA, t-SNE, UMAP, and 3-way comparative projections.
5. Anomaly & Pattern Detection: Isolation Forest, LOF, Explainability, Association Rules (Apriori & FP-Growth), Ego-network.
6. Evaluation & Results: Validation metrics, comparative benchmarking, and stability analysis.
"""

import os
import sys
import numpy as np
import pandas as pd

from preprocessing.loader import load_dataset, get_dataset_summary, clean_dataset
from preprocessing.feature_engineering import extract_account_features, get_feature_names
from preprocessing.scaler import scale_features, compute_sample_distance_metrics

from models.clustering import (
    compute_elbow_curve, run_kmeans, run_kmedoids, run_dbscan,
    run_hierarchical, compute_hierarchical_linkage, compare_scaling_effect
)
from models.anomaly import run_isolation_forest, run_lof, explain_account_anomaly
from models.pattern_mining import (
    discretize_transactions_for_arm, encode_transaction_baskets,
    run_apriori_rules, run_fpgrowth_rules
)
from models.evaluation import evaluate_clusters, compare_all_models, run_clustering_stability_analysis

from visualization.model_plots import (
    plot_elbow_curve, plot_dendrogram_matplotlib,
    plot_anomaly_score_distribution, plot_clusters_2d_scatter
)
from visualization.dimensionality_reduction import (
    compute_pca, compute_tsne, compute_umap, plot_dim_reduction_comparison
)
from network.graph_builder import build_transaction_graph
from network.network_viz import create_ego_network_plotly


def run_complete_academic_app_pipeline():
    print("==================================================")
    print("  FRAUDLINK: ACADEMIC 6-SECTION PIPELINE TESTS    ")
    print("==================================================\n")
    
    # Section 1: Overview & Data Ingestion
    print("[Section 1: Overview & Data Ingestion]")
    csv_path = "data/paysim_sample.csv"
    if not os.path.exists(csv_path):
        csv_path = "data/transactions.csv"
        
    df_raw = load_dataset(csv_path, sample_size=3000)
    df_clean, audit = clean_dataset(df_raw)
    summary = get_dataset_summary(df_clean)
    assert summary["total_rows"] > 0
    print(f"  ✓ Loaded {summary['total_rows']} rows, {summary['total_unique_accounts']} accounts.")
    
    # Section 2: Data Exploration, Distance Metrics & Scaling
    print("\n[Section 2: Preprocessing, Distance Metrics & Scaling]")
    raw_features_df, ground_truth = extract_account_features(df_clean)
    feature_cols = get_feature_names()
    scaled_df, scaler = scale_features(raw_features_df, feature_cols)
    X = scaled_df.values
    raw_X = raw_features_df[feature_cols].values
    assert scaled_df.shape[1] == 18
    
    dist_res = compute_sample_distance_metrics(X[0], X[1])
    assert dist_res["euclidean_distance"] >= 0
    assert dist_res["manhattan_distance"] >= 0
    
    scale_cmp = compare_scaling_effect(raw_X, X, n_clusters=3)
    assert scale_cmp["unscaled"]["inertia"] > 0
    print(f"  ✓ Preprocessing & distance metrics verified. 18 features scaled.")
    
    # Section 3: Clustering Analysis (All 4 algorithms)
    print("\n[Section 3: Clustering Analysis (4 Algorithms)]")
    km = run_kmeans(X, n_clusters=4)
    kmed = run_kmedoids(X, n_clusters=3, metric="euclidean")
    hac = run_hierarchical(X, n_clusters=3, linkage_method="ward")
    db = run_dbscan(X, eps=1.5, min_samples=5)
    
    assert len(km["labels"]) == len(X)
    assert len(kmed["labels"]) == len(X)
    assert len(hac["labels"]) == len(X)
    assert len(db["labels"]) == len(X)
    
    elbow = compute_elbow_curve(X, k_range=range(2, 5))
    dendro_mat = compute_hierarchical_linkage(X, method="ward", sample_size=50)
    assert len(elbow["inertias"]) == 3
    assert dendro_mat.shape[0] == 49
    print(f"  ✓ K-Means, K-Medoids, Hierarchical, DBSCAN, Elbow, and Dendrogram verified.")
    
    # Section 4: Dimensionality Reduction (PCA, t-SNE, UMAP)
    print("\n[Section 4: Dimensionality Reduction (PCA, t-SNE, UMAP)]")
    pca_data = compute_pca(X, n_components=2)
    tsne_data = compute_tsne(X, n_components=2, perplexity=25.0, max_samples=500)
    umap_data = compute_umap(X, n_components=2, n_neighbors=15, max_samples=500)
    
    assert pca_data["coords"].shape == (len(X), 2)
    assert tsne_data["coords"].shape[1] == 2
    assert umap_data["coords"].shape[1] == 2
    
    fig_3way = plot_dim_reduction_comparison(
        pca_data, tsne_data, umap_data,
        list(scaled_df.index), km["anomaly_flags"]
    )
    assert fig_3way is not None
    print(f"  ✓ PCA ({pca_data['total_variance_explained']*100:.1f}%), t-SNE, and UMAP verified.")
    
    # Section 5: Anomaly & Pattern Detection (iForest, LOF, ARM, Ego-Net)
    print("\n[Section 5: Anomaly & Pattern Detection]")
    iso = run_isolation_forest(X, contamination=0.03)
    lof = run_lof(X, contamination=0.03)
    assert iso["outlier_count"] > 0
    assert lof["outlier_count"] > 0
    
    flagged_acc = scaled_df.index[iso["flags"] == -1][0]
    exps = explain_account_anomaly(scaled_df, raw_features_df, flagged_acc)
    assert len(exps) > 0
    
    # Association Rule Mining
    baskets = discretize_transactions_for_arm(df_clean)
    encoded_baskets = encode_transaction_baskets(baskets)
    itemsets_ap, rules_ap = run_apriori_rules(encoded_baskets, min_support=0.08, min_confidence=0.3)
    itemsets_fp, rules_fp = run_fpgrowth_rules(encoded_baskets, min_support=0.08, min_confidence=0.3)
    assert len(itemsets_ap) > 0
    assert len(itemsets_fp) > 0
    
    # Ego-Network
    G = build_transaction_graph(df_clean)
    fig_ego = create_ego_network_plotly(G, flagged_acc, max_neighbors=10)
    assert fig_ego is not None
    print(f"  ✓ Anomaly detection, ARM (Apriori & FP-Growth), and Ego-network verified.")
    
    # Section 6: Evaluation & Results
    print("\n[Section 6: Evaluation & Results]")
    all_models = {
        "K-Means": km,
        "K-Medoids": kmed,
        "Hierarchical": hac,
        "DBSCAN": db,
        "Isolation Forest": iso,
        "Local Outlier Factor": lof
    }
    comp_df = compare_all_models(X, all_models)
    assert len(comp_df) == 6
    
    stab = run_clustering_stability_analysis(X, k=3, n_runs=3)
    assert "mean_silhouette" in stab
    print(f"  ✓ Master Benchmark ({len(comp_df)} models) & Stability ({stab['stability_level']}) verified.")
    
    print("\n==================================================")
    print("   ALL 6 ACADEMIC SECTIONS VERIFIED SUCCESSFULLY! ")
    print("==================================================")


def test_app_pages():
    run_complete_academic_app_pipeline()


if __name__ == "__main__":
    run_complete_academic_app_pipeline()
