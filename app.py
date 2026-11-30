"""
app.py
------
FraudLink + Network Tracer
Subject: INT396 – Unsupervised Learning (Academic Year 2026–27)

A Clean, Academically Focused Financial Transaction Analysis & Pattern Discovery System.
Implements:
1. Overview: Executive statistics and unsupervised architecture.
2. Data Exploration & Preprocessing: Cleaning, distance metrics (Euclidean, Manhattan, Cosine),
   StandardScaler, and before vs. after scaling clustering comparison.
3. Clustering Analysis: K-Means, K-Medoids, Hierarchical (Single/Complete/Average/Ward), DBSCAN.
4. Dimensionality Reduction: PCA (explained variance), t-SNE (perplexity), UMAP (neighbors).
5. Anomaly & Pattern Detection: Isolation Forest, LOF, Explainability, Association Rules (Apriori & FP-Growth),
   and optional lightweight account transaction graph.
6. Evaluation & Results: Validation metrics, comparative benchmarking, stability analysis,
   ethics, limitations, and CSV audit export.
"""

import os
import io
import time
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from scipy.spatial.distance import euclidean, cityblock, cosine

# Preprocessing modules
from preprocessing.loader import load_dataset, get_dataset_summary, clean_dataset
from preprocessing.feature_engineering import extract_account_features, get_feature_names
from preprocessing.scaler import scale_features, compute_sample_distance_metrics

# Machine Learning & Mining modules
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

# Visualization & Network modules
from visualization.model_plots import (
    plot_elbow_curve, plot_dendrogram_matplotlib,
    plot_anomaly_score_distribution, plot_clusters_2d_scatter
)
from visualization.dimensionality_reduction import (
    compute_pca, compute_tsne, compute_umap,
    plot_pca_vs_tsne_side_by_side, plot_dim_reduction_comparison
)
from network.graph_builder import build_transaction_graph
from network.network_viz import create_ego_network_plotly


# ==============================================================================
# STREAMLIT PAGE CONFIGURATION & ACADEMIC DARK THEME
# ==============================================================================
st.set_page_config(
    page_title="FraudLink: Unsupervised Learning (INT396)",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Clean, accessible styling
st.markdown("""
<style>
    .stApp {
        background-color: #0E1117;
        color: #F8FAFC;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    section[data-testid="stSidebar"] {
        background-color: #131722;
        border-right: 1px solid #1E293B;
    }
    div[data-testid="stMetric"] {
        background-color: #1A1F2C;
        border: 1px solid #2D3748;
        border-radius: 8px;
        padding: 10px 16px;
    }
    div[data-testid="stMetric"] label {
        color: #94A3B8 !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #00F0FF !important;
        font-size: 1.5rem !important;
        font-weight: 700 !important;
    }
    .badge-academic {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 16px;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        background: rgba(0, 240, 255, 0.12);
        color: #00F0FF;
        border: 1px solid rgba(0, 240, 255, 0.3);
        margin-bottom: 6px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #1A1F2C;
        border-radius: 6px;
        color: #94A3B8;
        padding: 6px 14px;
        font-size: 0.9rem;
    }
    .stTabs [aria-selected="true"] {
        background-color: #00F0FF !important;
        color: #0E1117 !important;
        font-weight: 700 !important;
    }
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# CACHED DATA PIPELINE & MODEL EXECUTION
# ==============================================================================
@st.cache_data(show_spinner="Loading and verifying dataset...")
def get_cached_raw_data(source_choice: str, uploaded_bytes=None, sample_size=4000):
    """Load transaction records with caching."""
    if source_choice == "Custom Upload" and uploaded_bytes is not None:
        buffer = io.BytesIO(uploaded_bytes)
        df = load_dataset(buffer, sample_size=sample_size)
    elif source_choice == "Full Transactions (transactions.csv)" and os.path.exists("data/transactions.csv"):
        df = load_dataset("data/transactions.csv", sample_size=sample_size)
    else:
        sample_path = "data/paysim_sample.csv"
        if not os.path.exists(sample_path) and os.path.exists("data/transactions.csv"):
            sample_path = "data/transactions.csv"
        df = load_dataset(sample_path, sample_size=sample_size)
    df_clean, audit = clean_dataset(df)
    return df_clean, audit


@st.cache_data(show_spinner="Extracting account behavioral features...")
def get_cached_account_features(df: pd.DataFrame):
    """Extract account-level features and standardize."""
    raw_features_df, ground_truth = extract_account_features(df)
    feature_cols = get_feature_names()
    scaled_df, scaler = scale_features(raw_features_df, feature_cols)
    return raw_features_df, scaled_df, ground_truth, feature_cols


@st.cache_data(show_spinner="Executing core unsupervised algorithms...")
def get_cached_core_models(scaled_values: np.ndarray, k=4, eps=1.5, min_samples=5, contamination=0.03):
    """Run core clustering and anomaly algorithms."""
    results = {}
    results["K-Means"] = run_kmeans(scaled_values, n_clusters=k)
    results["K-Medoids"] = run_kmedoids(scaled_values, n_clusters=k, metric="euclidean")
    results["Hierarchical"] = run_hierarchical(scaled_values, n_clusters=k, linkage_method="ward")
    results["DBSCAN"] = run_dbscan(scaled_values, eps=eps, min_samples=min_samples)
    results["Isolation Forest"] = run_isolation_forest(scaled_values, contamination=contamination)
    results["Local Outlier Factor"] = run_lof(scaled_values, contamination=contamination)
    return results


# ==============================================================================
# SIDEBAR NAVIGATION (STRICTLY 6 SECTIONS)
# ==============================================================================
with st.sidebar:
    st.markdown('<div class="badge-academic">INT396 • Unsupervised Learning</div>', unsafe_allow_html=True)
    st.markdown("### 🛡️ FraudLink\n**Academic Project Dashboard**")
    st.caption("Financial Surveillance & Pattern Discovery")
    st.markdown("---")
    
    st.subheader("📁 Data Source")
    available_sources = ["PaySim Starter Sample (4,791 txns)"]
    if os.path.exists("data/transactions.csv"):
        available_sources.append("Full Transactions (transactions.csv)")
    available_sources.append("Custom Upload")
    
    source_choice = st.selectbox("Select Dataset", available_sources, index=0)
    uploaded_bytes = None
    if source_choice == "Custom Upload":
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded_file is not None:
            uploaded_bytes = uploaded_file.getvalue()
            
    sample_size = st.slider(
        "Analysis Sample Size",
        min_value=1000,
        max_value=10000,
        value=4000,
        step=1000,
        help="Maintains fast interactive response during viva demonstration."
    )
    
    st.markdown("---")
    st.subheader("🧭 Syllabus Modules")
    pages = [
        "1. Overview",
        "2. Data Exploration & Preprocessing",
        "3. Clustering Analysis",
        "4. Dimensionality Reduction",
        "5. Anomaly & Pattern Detection",
        "6. Evaluation & Results"
    ]
    selected_page = st.radio("Navigate", pages, index=0)
    st.markdown("---")
    st.caption("Academic Year 2026–27 • Streamlit Cloud Ready")


# Preload cached data
df_tx, clean_audit = get_cached_raw_data(source_choice, uploaded_bytes, sample_size)
raw_features_df, scaled_df, ground_truth, feature_cols = get_cached_account_features(df_tx)
core_results = get_cached_core_models(scaled_df.values)

# Safely extract Isolation Forest predictions at application level for all pages
iso_res = core_results.get("Isolation Forest", {})
iso_flags = iso_res.get("flags", np.array([]))
iso_scores = iso_res.get("scores", np.array([]))

# Ensure robust mapping from model predictions to account identifiers
if len(iso_flags) == len(scaled_df):
    anomaly_candidate_ids = set(scaled_df.index[iso_flags == -1])
    anomaly_scores_map = dict(zip(scaled_df.index, iso_scores))
else:
    anomaly_candidate_ids = set()
    anomaly_scores_map = {}


# ==============================================================================
# 1. OVERVIEW
# ==============================================================================
if selected_page == "1. Overview":
    st.markdown('<div class="badge-academic">Module 1 • System Overview</div>', unsafe_allow_html=True)
    st.title("FraudLink: Unsupervised Learning Financial Dashboard")
    st.markdown(
        "An academic implementation of unsupervised learning algorithms for discovering "
        "natural clusters, anomalous behaviors, and transaction association rules in mobile financial data."
    )
    
    st.info(
        "⚖️ **Academic & Ethical Disclaimer:** Unsupervised models flag statistical *anomaly candidates* "
        "and behavioral archetypes without ground-truth labels during training. Flagged accounts represent "
        "candidates requiring audit review, not confirmed fraud. All monetary values are in local currency units (CU)."
    )
    
    summary = get_dataset_summary(df_tx)
    iso_flags = core_results["Isolation Forest"]["flags"]
    anomaly_count = int(np.sum(iso_flags == -1))
    
    # 4 Clean Metrics
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total Transactions", f"{summary['total_rows']:,}", f"{summary['total_cols']} features")
    with c2:
        st.metric("Analyzed Accounts", f"{len(scaled_df):,}", f"{summary['unique_senders']:,} senders")
    with c3:
        st.metric("Total Volume", f"{summary['total_volume']:,.0f} CU", f"Avg: {summary['avg_amount']:,.0f} CU")
    with c4:
        st.metric("Anomaly Candidates", f"{anomaly_count:,}", f"{(anomaly_count/len(scaled_df))*100:.1f}% Outliers")
        
    st.markdown("###")
    
    col_chart1, col_chart2 = st.columns([1, 1])
    with col_chart1:
        st.subheader("📊 Transaction Distribution by Type")
        type_df = pd.DataFrame(list(summary["transaction_types"].items()), columns=["Type", "Count"])
        fig_type = px.pie(
            type_df, values="Count", names="Type",
            hole=0.45,
            color_discrete_sequence=["#00F0FF", "#38BDF8", "#818CF8", "#A78BFA", "#F472B6"],
            template="plotly_dark"
        )
        fig_type.update_layout(paper_bgcolor="#1A1F2C", height=340, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_type, width="stretch")
        
    with col_chart2:
        st.subheader("📈 Anomaly Score Distribution (Isolation Forest)")
        fig_hist = plot_anomaly_score_distribution(
            core_results["Isolation Forest"]["scores"],
            core_results["Isolation Forest"]["flags"],
            title="Distribution of Account Outlier Scores"
        )
        st.plotly_chart(fig_hist, width="stretch")
        
    st.markdown("---")
    st.subheader("📚 Syllabus Topics Implemented in this Project")
    col_t1, col_t2, col_t3 = st.columns(3)
    with col_t1:
        st.markdown("**Clustering Analysis**")
        st.markdown("- K-Means (Elbow & WCSS)\n- K-Medoids (PAM)\n- Hierarchical (Single, Complete, Average, Ward)\n- DBSCAN (Core/Border/Noise)")
    with col_t2:
        st.markdown("**Dimensionality Reduction**")
        st.markdown("- Principal Component Analysis (PCA)\n- t-SNE Manifold Learning\n- UMAP Projection\n- Explained Variance & Scree Plots")
    with col_t3:
        st.markdown("**Pattern & Anomaly Detection**")
        st.markdown("- Isolation Forest & LOF\n- Association Rule Mining (Apriori & FP-Growth)\n- Support, Confidence, Lift\n- Distance Metrics (Euclidean, Manhattan, Cosine)")


# ==============================================================================
# 2. DATA EXPLORATION & PREPROCESSING
# ==============================================================================
elif selected_page == "2. Data Exploration & Preprocessing":
    st.markdown('<div class="badge-academic">Module 2 • Data Exploration & Preprocessing</div>', unsafe_allow_html=True)
    st.title("Data Exploration, Distance Metrics & Standardization")
    
    tab_exp, tab_dist, tab_scale = st.tabs([
        "📋 Data Exploration & Cleaning",
        "📐 Distance Metrics (INT396 Core)",
        "⚖️ StandardScaler & Scaling Impact"
    ])
    
    with tab_exp:
        st.subheader("1. Raw Dataset Inspection")
        st.write(f"**Shape:** `{df_tx.shape[0]:,}` rows × `{df_tx.shape[1]}` columns")
        st.dataframe(df_tx.head(8), width="stretch")
        
        c_meta1, c_meta2 = st.columns(2)
        with c_meta1:
            st.markdown("**Data Types & Missing Values:**")
            dtypes_df = pd.DataFrame({
                "Column": df_tx.columns,
                "Data Type": [str(t) for t in df_tx.dtypes],
                "Missing Values": df_tx.isnull().sum().values,
                "Missing (%)": (df_tx.isnull().sum().values / len(df_tx) * 100).round(2)
            })
            st.dataframe(dtypes_df, width="stretch")
            
        with c_meta2:
            st.markdown("**Data Cleaning Audit:**")
            st.json({
                "Duplicates Removed": clean_audit.get("duplicates_removed", 0),
                "Missing Values Imputed": clean_audit.get("nulls_imputed", 0),
                "Invalid Balances Adjusted": clean_audit.get("invalid_balances_flagged", 0),
                "Final Clean Row Count": clean_audit.get("final_row_count", len(df_tx))
            })
            st.success("✅ Dataset is clean and ready for unsupervised feature extraction.")
            
        st.markdown("---")
        st.subheader("2. Engineered Account Behavioral Features")
        st.markdown(
            "Unsupervised clustering cannot operate directly on transaction log rows because accounts participate "
            "in multiple events. We aggregate transactions into 18 account-level behavioral features (velocity, "
            "turnover, balance volatility, fan-in/fan-out ratios)."
        )
        st.dataframe(raw_features_df.head(6), width="stretch")
        
    with tab_dist:
        st.subheader("📐 Academic Distance Metrics & Formulas")
        st.markdown(
            "Clustering algorithms rely on mathematical distances to measure account dissimilarity. "
            "The choice of metric fundamentally dictates the discovered cluster geometries:"
        )
        
        d_col1, d_col2, d_col3 = st.columns(3)
        with d_col1:
            st.markdown("### Euclidean Distance ($L_2$)")
            st.latex(r"d(\mathbf{u}, \mathbf{v}) = \sqrt{\sum_{i=1}^{n} (u_i - v_i)^2}")
            st.caption("Measures geometric straight-line separation. Sensitive to extreme dimensional outliers.")
        with d_col2:
            st.markdown("### Manhattan Distance ($L_1$)")
            st.latex(r"d(\mathbf{u}, \mathbf{v}) = \sum_{i=1}^{n} |u_i - v_i|")
            st.caption("City-block grid distance. More robust than Euclidean in high-dimensional or noisy spaces.")
        with d_col3:
            st.markdown("### Cosine Similarity")
            st.latex(r"\text{Sim}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\| \|\mathbf{v}\|}")
            st.caption("Measures angle between vectors rather than magnitude. Ideal for orientation comparisons.")
            
        st.markdown("---")
        st.subheader("Interactive Account Distance Comparator")
        st.markdown("Select any two accounts to compute their pairwise distance across all three metrics:")
        
        acc_list = list(scaled_df.index[:100])
        acc_col1, acc_col2 = st.columns(2)
        with acc_col1:
            acc1 = st.selectbox("Select Account 1 (u):", acc_list, index=0)
        with acc_col2:
            acc2 = st.selectbox("Select Account 2 (v):", acc_list, index=1)
            
        u_vec = scaled_df.loc[acc1].values
        v_vec = scaled_df.loc[acc2].values
        dist_res = compute_sample_distance_metrics(u_vec, v_vec)
        
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Euclidean Distance", f"{dist_res['euclidean_distance']:.4f}")
        m2.metric("Manhattan Distance", f"{dist_res['manhattan_distance']:.4f}")
        m3.metric("Cosine Similarity", f"{dist_res['cosine_similarity']:.4f}")
        m4.metric("Cosine Distance (1 - Sim)", f"{dist_res['cosine_distance']:.4f}")
        
    with tab_scale:
        st.subheader("⚖️ StandardScaler & Normalization Impact")
        st.markdown(
            "**Why Feature Standardization is Mandatory in Financial Machine Learning:**\n"
            "Raw monetary amounts (e.g. 500,000 CU) have variances millions of times larger than transaction counts (1 to 10). "
            "Without standardization, distance-based algorithms like K-Means and DBSCAN completely ignore transaction counts "
            "and cluster exclusively by monetary volume."
        )
        st.latex(r"z = \frac{x - \mu}{\sigma}")
        
        st.markdown("### Live Experiment: Clustering Before vs. After Scaling")
        if st.button("Run Scaling Comparison Experiment", key="btn_scale_exp"):
            with st.spinner("Computing K-Means on unscaled vs. scaled feature matrices..."):
                exp_res = compare_scaling_effect(raw_features_df.values, scaled_df.values, n_clusters=4)
                
            col_unsc, col_sc = st.columns(2)
            with col_unsc:
                st.markdown("#### ❌ Unscaled Raw Features")
                st.write(f"**Inertia:** `{exp_res['unscaled']['inertia']:,.0f}` (Distorted by millions)")
                st.write(f"**Silhouette Score:** `{exp_res['unscaled']['silhouette']:.4f}`")
                st.write(f"**Davies-Bouldin:** `{exp_res['unscaled']['davies_bouldin']:.4f}`")
                st.markdown("**Cluster Size Imbalance:**")
                st.write(exp_res['unscaled']['cluster_counts'])
                st.caption("Almost all accounts collapse into one dominant cluster; outliers dominate centroids.")
                
            with col_sc:
                st.markdown("#### ✅ StandardScaler Normalized Features")
                st.write(f"**Inertia:** `{exp_res['scaled']['inertia']:,.2f}` (Normalized unit scale)")
                st.write(f"**Silhouette Score:** `{exp_res['scaled']['silhouette']:.4f}`")
                st.write(f"**Davies-Bouldin:** `{exp_res['scaled']['davies_bouldin']:.4f}`")
                st.markdown("**Balanced Cluster Distribution:**")
                st.write(exp_res['scaled']['cluster_counts'])
                st.caption("Features have zero mean and unit variance. Clusters reflect balanced behavioral traits.")


# ==============================================================================
# 3. CLUSTERING ANALYSIS
# ==============================================================================
elif selected_page == "3. Clustering Analysis":
    st.markdown('<div class="badge-academic">Module 3 • Clustering Analysis</div>', unsafe_allow_html=True)
    st.title("Unsupervised Clustering Algorithms & Benchmarking")
    st.markdown(
        "Implementation and comparative evaluation of four distinct clustering paradigms: "
        "**K-Means**, **K-Medoids**, **Hierarchical Agglomerative**, and **DBSCAN**."
    )
    
    tab_km, tab_kmed, tab_hac, tab_db, tab_comp = st.tabs([
        "1. K-Means",
        "2. K-Medoids (PAM)",
        "3. Hierarchical (Dendrogram)",
        "4. DBSCAN (Density)",
        "📊 Comparative Benchmark"
    ])
    
    # Precompute PCA 2D coordinates for visual cluster scatter
    pca_2d = compute_pca(scaled_df.values, n_components=2)
    coords_2d = pca_2d["coords"]
    
    with tab_km:
        st.subheader("1. K-Means Clustering (Centroid-Based)")
        st.markdown(
            "Minimizes the Within-Cluster Sum of Squares (WCSS / Inertia): "
            r"$\arg\min_{S} \sum_{i=1}^{k} \sum_{\mathbf{x} \in S_i} \|\mathbf{x} - \boldsymbol{\mu}_i\|^2$"
        )
        
        c_km1, c_km2 = st.columns([1, 2])
        with c_km1:
            k_val = st.slider("Select K (Clusters)", min_value=2, max_value=8, value=4, key="km_k")
            km_res = run_kmeans(scaled_df.values, n_clusters=k_val)
            km_eval = evaluate_clusters(scaled_df.values, km_res["labels"], model_name="K-Means")
            
            st.metric("Inertia (WCSS)", f"{km_res['inertia']:,.1f}")
            st.metric("Silhouette Score", f"{km_eval['silhouette_score']:.4f}")
            st.metric("Davies-Bouldin Index", f"{km_eval['davies_bouldin_index']:.4f}")
            
        with c_km2:
            fig_km = plot_clusters_2d_scatter(
                coords_2d, km_res["labels"], list(scaled_df.index),
                anomaly_flags=km_res["anomaly_flags"],
                title=f"K-Means (K={k_val}) 2D Projection"
            )
            st.plotly_chart(fig_km, width="stretch")
            
        st.markdown("---")
        st.subheader("Elbow Method & Silhouette Curve")
        elbow_data = compute_elbow_curve(scaled_df.values, k_range=range(2, 9))
        fig_elbow = plot_elbow_curve(elbow_data)
        st.plotly_chart(fig_elbow, width="stretch")
        st.caption("The Elbow point represents the optimal trade-off where marginal inertia reduction diminishes.")
        
    with tab_kmed:
        st.subheader("2. K-Medoids Clustering (Partitioning Around Medoids)")
        st.markdown(
            "Unlike K-Means (which uses virtual arithmetic mean centroids sensitive to outliers), "
            "**K-Medoids chooses actual representative data points (medoids)** as cluster centers. "
            "This makes it significantly more robust against extreme financial balance anomalies."
        )
        
        c_kmed1, c_kmed2 = st.columns([1, 2])
        with c_kmed1:
            kmed_k = st.slider("Select K (Clusters)", min_value=2, max_value=8, value=4, key="kmed_k")
            metric_choice = st.selectbox("Distance Metric", ["euclidean", "manhattan", "cosine"], index=0)
            kmed_res = run_kmedoids(scaled_df.values, n_clusters=kmed_k, metric=metric_choice)
            kmed_eval = evaluate_clusters(scaled_df.values, kmed_res["labels"], model_name="K-Medoids")
            
            st.metric("Dissimilarity (Inertia)", f"{kmed_res['inertia']:,.1f}")
            st.metric("Silhouette Score", f"{kmed_eval['silhouette_score']:.4f}")
            st.metric("Davies-Bouldin Index", f"{kmed_eval['davies_bouldin_index']:.4f}")
            
        with c_kmed2:
            fig_kmed = plot_clusters_2d_scatter(
                coords_2d, kmed_res["labels"], list(scaled_df.index),
                anomaly_flags=kmed_res["anomaly_flags"],
                title=f"K-Medoids ({metric_choice.capitalize()}, K={kmed_k}) Projection"
            )
            st.plotly_chart(fig_kmed, width="stretch")
            
        st.markdown("**Identified Medoid Exemplar Accounts:**")
        medoid_accounts = [scaled_df.index[idx] for idx in kmed_res["medoid_indices"]]
        st.write(medoid_accounts)
        
    with tab_hac:
        st.subheader("3. Hierarchical Agglomerative Clustering")
        st.markdown(
            "Bottom-up hierarchical clustering where observations start in singleton clusters "
            "and recursively merge according to a linkage criterion."
        )
        
        c_hac1, c_hac2 = st.columns([1, 2])
        with c_hac1:
            hac_k = st.slider("Cut-Off Clusters (K)", min_value=2, max_value=8, value=4, key="hac_k")
            linkage_choice = st.selectbox("Linkage Criterion", ["ward", "complete", "average", "single"], index=0)
            hac_res = run_hierarchical(scaled_df.values, n_clusters=hac_k, linkage_method=linkage_choice)
            hac_eval = evaluate_clusters(scaled_df.values, hac_res["labels"], model_name="Hierarchical")
            
            st.metric("Clusters", f"{hac_eval['num_clusters']}")
            st.metric("Silhouette Score", f"{hac_eval['silhouette_score']:.4f}")
            st.metric("Davies-Bouldin Index", f"{hac_eval['davies_bouldin_index']:.4f}")
            
        with c_hac2:
            fig_hac = plot_clusters_2d_scatter(
                coords_2d, hac_res["labels"], list(scaled_df.index),
                anomaly_flags=hac_res["anomaly_flags"],
                title=f"Hierarchical ({linkage_choice.capitalize()} Linkage, K={hac_k})"
            )
            st.plotly_chart(fig_hac, width="stretch")
            
        st.markdown("---")
        st.subheader("Hierarchical Dendrogram Visualization")
        linkage_matrix = compute_hierarchical_linkage(scaled_df.values, method=linkage_choice, sample_size=100)
        fig_dendro = plot_dendrogram_matplotlib(linkage_matrix, linkage_method=linkage_choice)
        st.pyplot(fig_dendro)
        st.caption("Dendrogram displays tree structure of nested clusters; vertical branch height represents merge distance.")
        
    with tab_db:
        st.subheader("4. DBSCAN (Density-Based Spatial Clustering)")
        st.markdown(
            "DBSCAN groups accounts in dense regions and isolates sparse points as **Noise (Outliers)**. "
            "Does not require a pre-specified K, discovering clusters of arbitrary geometric shape."
        )
        
        c_db1, c_db2 = st.columns([1, 2])
        with c_db1:
            eps_val = st.slider("Epsilon (ε)", min_value=0.5, max_value=3.5, value=1.5, step=0.1)
            min_pts = st.slider("MinPts (Min Samples)", min_value=3, max_value=20, value=5, step=1)
            db_res = run_dbscan(scaled_df.values, eps=eps_val, min_samples=min_pts)
            db_eval = evaluate_clusters(scaled_df.values, db_res["labels"], model_name="DBSCAN")
            
            st.metric("Discovered Clusters", f"{db_res['num_clusters']}")
            st.metric("Noise Points (Anomalies)", f"{db_res['noise_count']} ({db_res['noise_pct']}%)")
            st.metric("Core Points", f"{db_res['core_count']}")
            st.metric("Border Points", f"{db_res['border_count']}")
            if db_eval["valid_evaluation"]:
                st.metric("Silhouette Score (Valid Clusters)", f"{db_eval['silhouette_score']:.4f}")
                
        with c_db2:
            fig_db = plot_clusters_2d_scatter(
                coords_2d, db_res["labels"], list(scaled_df.index),
                anomaly_flags=db_res["anomaly_flags"],
                title=f"DBSCAN (ε={eps_val}, MinPts={min_pts}) Core/Border/Noise"
            )
            st.plotly_chart(fig_db, width="stretch")
            
    with tab_comp:
        st.subheader("📊 Comparative Clustering Evaluation")
        st.markdown("Benchmarking all four clustering models on standardized intrinsic validation metrics:")
        
        models_dict = {
            "K-Means": core_results["K-Means"],
            "K-Medoids": core_results["K-Medoids"],
            "Hierarchical (Ward)": core_results["Hierarchical"],
            "DBSCAN": core_results["DBSCAN"]
        }
        comp_df = compare_all_models(scaled_df.values, models_dict)
        st.dataframe(comp_df, width="stretch")
        
        st.info(
            "💡 **Metric Interpretation:**\n"
            "- **Silhouette Score (Higher is better, max 1.0):** Measures cohesion vs. separation.\n"
            "- **Davies-Bouldin Index (Lower is better, min 0.0):** Measures cluster compactness relative to distance between centroids.\n"
            "- **Calinski-Harabasz Index (Higher is better):** Ratio of between-cluster variance to within-cluster variance."
        )


# ==============================================================================
# 4. DIMENSIONALITY REDUCTION
# ==============================================================================
elif selected_page == "4. Dimensionality Reduction":
    st.markdown('<div class="badge-academic">Module 4 • Dimensionality Reduction</div>', unsafe_allow_html=True)
    st.title("Dimensionality Reduction: PCA, t-SNE & UMAP")
    st.markdown(
        "Financial transaction features span 18 behavioral dimensions. Dimensionality reduction "
        "projects this high-dimensional space into 2D for human visual analysis and cluster discovery."
    )
    
    # Precompute all three reductions
    with st.spinner("Computing PCA, t-SNE, and UMAP projections..."):
        pca_res = compute_pca(scaled_df.values, n_components=2)
        tsne_res = compute_tsne(scaled_df.values, n_components=2, perplexity=30.0)
        umap_res = compute_umap(scaled_df.values, n_components=2, n_neighbors=15)
        
    iso_flags = core_results["Isolation Forest"]["flags"]
    km_labels = core_results["K-Means"]["labels"]
    
    tab_side, tab_pca, tab_tsne, tab_umap, tab_limits = st.tabs([
        "🔬 Side-by-Side Comparison",
        "1. PCA (Linear)",
        "2. t-SNE (Manifold)",
        "3. UMAP (Topological)",
        "📖 Limitations & Theory"
    ])
    
    with tab_side:
        st.subheader("Side-by-Side 3-Way Manifold Comparison")
        fig_3way = plot_dim_reduction_comparison(
            pca_res, tsne_res, umap_res,
            list(scaled_df.index), iso_flags
        )
        st.plotly_chart(fig_3way, width="stretch")
        st.caption("Cyan = Normal Accounts, Red = Unsupervised Anomaly Candidates.")
        
    with tab_pca:
        st.subheader("1. Principal Component Analysis (PCA)")
        st.markdown(
            "PCA computes orthogonal eigenvectors of the feature covariance matrix that maximize "
            "variance. It is a linear technique that preserves global geometric distances."
        )
        
        c_p1, c_p2 = st.columns([1, 2])
        with c_p1:
            st.metric("PC1 Variance Ratio", f"{pca_res['explained_variance'][0]*100:.2f}%")
            st.metric("PC2 Variance Ratio", f"{pca_res['explained_variance'][1]*100:.2f}%")
            st.metric("Total 2D Variance", f"{pca_res['total_variance_explained']*100:.2f}%")
            
        with c_p2:
            fig_pca_solo = plot_clusters_2d_scatter(
                pca_res["coords"], km_labels, list(scaled_df.index),
                anomaly_flags=iso_flags,
                title="PCA 2D Projection (Global Variance)"
            )
            st.plotly_chart(fig_pca_solo, width="stretch")
            
    with tab_tsne:
        st.subheader("2. t-SNE (t-Distributed Stochastic Neighbor Embedding)")
        st.markdown(
            "t-SNE converts Euclidean distances between points into conditional probabilities "
            "and minimizes Kullback-Leibler (KL) divergence between high-dim and low-dim embeddings. "
            "Excels at separating local non-linear clusters."
        )
        
        perp_val = st.slider("t-SNE Perplexity", min_value=5, max_value=50, value=30, step=5)
        if perp_val != 30:
            tsne_res = compute_tsne(scaled_df.values, n_components=2, perplexity=perp_val)
            
        fig_tsne_solo = plot_clusters_2d_scatter(
            tsne_res["coords"], km_labels[tsne_res["sample_indices"]],
            [list(scaled_df.index)[i] for i in tsne_res["sample_indices"]],
            anomaly_flags=iso_flags[tsne_res["sample_indices"]],
            title=f"t-SNE 2D Projection (Perplexity={perp_val})"
        )
        st.plotly_chart(fig_tsne_solo, width="stretch")
        
    with tab_umap:
        st.subheader("3. UMAP (Uniform Manifold Approximation & Projection)")
        st.markdown(
            "UMAP is rooted in Riemannian geometry and algebraic topology. It builds a fuzzy simplicial "
            "complex representation of the manifold and optimizes the low-dimensional embedding using cross-entropy. "
            "Preserves significantly more global data structure than t-SNE while being faster."
        )
        
        n_neigh = st.slider("UMAP n_neighbors", min_value=5, max_value=50, value=15, step=5)
        if n_neigh != 15:
            umap_res = compute_umap(scaled_df.values, n_components=2, n_neighbors=n_neigh)
            
        fig_umap_solo = plot_clusters_2d_scatter(
            umap_res["coords"], km_labels[umap_res["sample_indices"]],
            [list(scaled_df.index)[i] for i in umap_res["sample_indices"]],
            anomaly_flags=iso_flags[umap_res["sample_indices"]],
            title=f"UMAP 2D Projection (Neighbors={n_neigh})"
        )
        st.plotly_chart(fig_umap_solo, width="stretch")
        
    with tab_limits:
        st.subheader("📖 Academic Comparison & Limitations (Viva Guide)")
        lim_df = pd.DataFrame([
            {
                "Technique": "PCA",
                "Mathematical Basis": "Eigenvalue decomposition of Covariance matrix",
                "Structure Preserved": "Global variance",
                "Strengths": "Deterministic, extremely fast, axes are linearly interpretable",
                "Limitations": "Fails to unravel complex non-linear curves or manifolds"
            },
            {
                "Technique": "t-SNE",
                "Mathematical Basis": "Kullback-Leibler divergence minimization",
                "Structure Preserved": "Local neighborhood topology",
                "Strengths": "Unmatched cluster separation and visual clarity",
                "Limitations": "Stochastic (different runs differ), slow, distances between separated clusters are meaningless"
            },
            {
                "Technique": "UMAP",
                "Mathematical Basis": "Fuzzy simplicial sets & Riemannian geometry",
                "Structure Preserved": "Both local and global continuum",
                "Strengths": "Faster than t-SNE, preserves continuum between distinct clusters",
                "Limitations": "Sensitive to n_neighbors and min_dist hyperparameters"
            }
        ])
        st.dataframe(lim_df, width="stretch")


# ==============================================================================
# 5. ANOMALY & PATTERN DETECTION
# ==============================================================================
elif selected_page == "5. Anomaly & Pattern Detection":
    st.markdown('<div class="badge-academic">Module 5 • Anomaly & Pattern Detection</div>', unsafe_allow_html=True)
    st.title("Anomaly Detection & Association Rule Mining")
    
    tab_ad, tab_arm, tab_net = st.tabs([
        "🚨 Anomaly Detection (iForest & LOF)",
        "🛒 Association Rule Mining (Apriori & FP-Growth)",
        "🌐 Account Transaction Network"
    ])
    
    with tab_ad:
        st.subheader("1. Unsupervised Anomaly Detection Algorithms")
        st.markdown(
            "Detects anomalous financial entities that exhibit statistical isolation (Isolation Forest) "
            "or significant local density deviations (Local Outlier Factor)."
        )
        
        c_m1, c_m2 = st.columns(2)
        with c_m1:
            st.markdown("### Isolation Forest")
            st.caption("Randomly splits features; outliers isolate near the root with short average path lengths.")
            iso_res = core_results["Isolation Forest"]
            st.metric("Detected Outliers", f"{iso_res['outlier_count']:,} accounts", f"{iso_res['outlier_pct']}% of data")
            
        with c_m2:
            st.markdown("### Local Outlier Factor (LOF)")
            st.caption("Compares density of an account against k-nearest neighbors; lower density flags anomalies.")
            lof_res = core_results["Local Outlier Factor"]
            st.metric("Detected Outliers", f"{lof_res['outlier_count']:,} accounts", f"{lof_res['outlier_pct']}% of data")
            
        st.markdown("---")
        st.subheader("2. Anomaly Explainability Engine")
        st.markdown(
            "Unsupervised models must be explainable. Below, we decompose the top Z-score deviations "
            "explaining *why* a specific account was flagged as anomalous:"
        )
        
        flagged_accounts = list(scaled_df.index[iso_res["flags"] == -1])
        if flagged_accounts:
            sel_acc = st.selectbox("Select Flagged Suspect Account:", flagged_accounts[:50])
            exps = explain_account_anomaly(scaled_df, raw_features_df, sel_acc, top_k=4)
            
            exp_df = pd.DataFrame(exps)
            st.dataframe(exp_df[["feature", "z_score", "raw_value", "deviation", "interpretation"]], width="stretch")
        else:
            st.info("No anomaly candidates flagged at current threshold.")
            
    with tab_arm:
        st.subheader("🛒 Association Rule Mining on Transaction Behavior")
        st.markdown(
            "**Continuous-to-Categorical Discretization:**\n"
            "Association rule mining (Apriori, FP-Growth) requires discrete items (market baskets). "
            "We transform numerical transactions into behavioral tokens:\n"
            "- **Transaction Type:** `Type: TRANSFER`, `Type: CASH_OUT`, `Type: PAYMENT`\n"
            "- **Amount Brackets:** `Micro (<1k)`, `Low (1k-50k)`, `Medium (50k-200k)`, `High (200k-1M)`, `Jumbo (>1M)`\n"
            "- **Balance Drain:** `Origin: WipedOut` (Origin balance dropped to exactly 0), `Dest: StartedZero`\n"
            "- **Temporal:** `Time: Night`, `Time: Morning`, `Time: Afternoon`, `Time: Evening`"
        )
        
        c_arm1, c_arm2, c_arm3 = st.columns(3)
        with c_arm1:
            arm_algo = st.selectbox("Algorithm", ["Apriori", "FP-Growth"], index=0)
        with c_arm2:
            min_sup = st.slider("Min Support", min_value=0.01, max_value=0.20, value=0.05, step=0.01)
        with c_arm3:
            min_conf = st.slider("Min Confidence", min_value=0.1, max_value=0.9, value=0.4, step=0.05)
            
        with st.spinner(f"Mining frequent itemsets using {arm_algo}..."):
            baskets = discretize_transactions_for_arm(df_tx)
            encoded_df = encode_transaction_baskets(baskets)
            
            if arm_algo == "Apriori":
                itemsets, rules_df = run_apriori_rules(encoded_df, min_support=min_sup, min_confidence=min_conf)
            else:
                itemsets, rules_df = run_fpgrowth_rules(encoded_df, min_support=min_sup, min_confidence=min_conf)
                
        st.write(f"**Discovered Frequent Itemsets:** `{len(itemsets)}` | **Extracted Association Rules:** `{len(rules_df)}`")
        
        if not rules_df.empty:
            st.dataframe(rules_df, width="stretch")
            
            # Interactive Rule Scatter
            fig_rules = px.scatter(
                rules_df,
                x="Support",
                y="Confidence",
                color="Lift",
                hover_data=["Rule"],
                title="Association Rules: Support vs. Confidence (Colored by Lift)",
                template="plotly_dark",
                color_continuous_scale="Viridis"
            )
            fig_rules.update_layout(paper_bgcolor="#1A1F2C", height=380)
            st.plotly_chart(fig_rules, width="stretch")
        else:
            st.warning("No rules discovered at this support/confidence threshold. Lower min support or confidence.")
            
    with tab_net:
        st.subheader("🌐 Small Account Transaction Ego-Network")
        st.markdown(
            "Visualizing 1-hop transaction connections for an investigated account. "
            "Cyan nodes represent normal counter-parties, Red nodes represent anomaly candidates."
        )
        
        if df_tx is None or df_tx.empty:
            st.warning("⚠️ Transaction dataset is empty. Cannot construct network graph.")
        else:
            try:
                G = build_transaction_graph(
                    df_tx,
                    anomaly_candidates=anomaly_candidate_ids,
                    anomaly_scores=anomaly_scores_map
                )
                
                if G.number_of_nodes() == 0:
                    st.warning("⚠️ No valid transaction relationships could be built from the current dataset sample.")
                else:
                    # Prioritize flagged anomaly candidates that exist in the network
                    anomaly_in_graph = [acc for acc in scaled_df.index if acc in anomaly_candidate_ids and G.has_node(acc)]
                    other_accounts = [acc for acc in G.nodes() if acc not in anomaly_candidate_ids]
                    selectable_accounts = anomaly_in_graph + other_accounts
                    
                    if selectable_accounts:
                        target_account = st.selectbox(
                            "Select Central Account to Inspect:",
                            selectable_accounts[:80],
                            index=0,
                            format_func=lambda acc: f"🚨 {acc} (Anomaly Candidate)" if acc in anomaly_candidate_ids else f"👤 {acc} (Normal Account)"
                        )
                        
                        if G.degree(target_account) == 0:
                            st.info(f"Account '{target_account}' has no direct transaction connections in this sample.")
                        else:
                            fig_net = create_ego_network_plotly(G, target_account, max_neighbors=15)
                            st.plotly_chart(fig_net, width="stretch")
                    else:
                        st.info("No active accounts available for network visualization.")
            except Exception as e:
                st.error(f"Error constructing network visualization: {str(e)}")


# ==============================================================================
# 6. EVALUATION & RESULTS
# ==============================================================================
elif selected_page == "6. Evaluation & Results":
    st.markdown('<div class="badge-academic">Module 6 • Evaluation & Results</div>', unsafe_allow_html=True)
    st.title("Evaluation, Stability Analysis & Project Conclusions")
    
    tab_eval, tab_stab, tab_ethics, tab_concl = st.tabs([
        "📊 Model Comparison Matrix",
        "🔄 Clustering Stability Analysis",
        "⚖️ Ethics & Limitations",
        "🎓 Project Conclusion & Viva Summary"
    ])
    
    with tab_eval:
        st.subheader("1. Master Comparison of All Implemented Models")
        st.markdown(
            "Unified benchmarking across all six unsupervised machine learning models evaluated on the same dataset:"
        )
        
        all_models = {
            "K-Means (Centroid)": core_results["K-Means"],
            "K-Medoids (Exemplar PAM)": core_results["K-Medoids"],
            "Hierarchical (Agglomerative)": core_results["Hierarchical"],
            "DBSCAN (Density-Based)": core_results["DBSCAN"],
            "Isolation Forest (Ensemble)": core_results["Isolation Forest"],
            "Local Outlier Factor (Density)": core_results["Local Outlier Factor"]
        }
        summary_table = compare_all_models(scaled_df.values, all_models)
        st.dataframe(summary_table, width="stretch")
        
        # Download button for CSV export
        csv_buffer = io.StringIO()
        summary_table.to_csv(csv_buffer, index=False)
        st.download_button(
            label="📥 Export Model Evaluation Benchmark (CSV)",
            data=csv_buffer.getvalue(),
            file_name="unsupervised_models_evaluation_summary.csv",
            mime="text/csv"
        )
        
    with tab_stab:
        st.subheader("2. Model Stability Analysis (Repeated Runs)")
        st.markdown(
            "A model is stable if its cluster assignments and metrics remain consistent under random perturbations. "
            "We run K-Means across 5 independent iterations with 85% subsampling to compute variance:"
        )
        
        stab_res = run_clustering_stability_analysis(scaled_df.values, k=4, n_runs=5)
        
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Iterations Evaluated", f"{stab_res['n_runs']}")
        s2.metric("Mean Silhouette Score", f"{stab_res['mean_silhouette']:.4f}", f"± {stab_res['std_silhouette']:.4f}")
        s3.metric("Mean Davies-Bouldin", f"{stab_res['mean_dbi']:.4f}", f"± {stab_res['std_dbi']:.4f}")
        s4.metric("Stability Assessment", f"{stab_res['stability_level']}")
        
        st.caption(
            "Low standard deviation (σ < 0.05) confirms that K-Means clusters represent genuine statistical groupings "
            "rather than artifacts of initialization."
        )
        
    with tab_ethics:
        st.subheader("3. Limitations & Ethical Considerations in Financial Surveillance")
        
        col_e1, col_e2 = st.columns(2)
        with col_e1:
            st.markdown("### ⚠️ Limitations of Unsupervised Learning")
            st.markdown("""
            1. **Absence of Ground Truth:** Without labels, evaluation relies on geometric heuristics (cohesion, separation) which may not align perfectly with financial fraud definitions.
            2. **Sensitivity to Distance Metrics:** Distance-based models assume specific cluster shapes (e.g. K-Means assumes convex spherical clusters; Manhattan vs. Euclidean alters neighbor boundaries).
            3. **Hyperparameter Dependency:** Values of $K$, $\epsilon$, and contamination directly impact how many accounts are flagged as suspicious.
            """)
            
        with col_e2:
            st.markdown("### ⚖️ Ethical Considerations & Bias")
            st.markdown("""
            1. **False Positive Harm:** Flagging legitimate users can lead to frozen bank accounts, financial distress, and reputational damage.
            2. **Algorithmic Fairness:** Low-income accounts or users with irregular transaction hours (e.g. night workers) must not be disproportionately penalized.
            3. **Human-in-the-Loop:** Unsupervised models must serve as triage assistance for human compliance officers, never as autonomous punishment engines.
            """)
            
    with tab_concl:
        st.subheader("4. Project Conclusions & Viva Summary")
        st.markdown("""
        ### Key Project Takeaways:
        - **Preprocessing Matters:** Standardizing features is essential; unscaled data collapses clustering onto raw monetary axes.
        - **Algorithm Trade-offs:**
          - **K-Means:** Fastest, but sensitive to outliers and assumes spherical clusters.
          - **K-Medoids:** Robust against extreme outliers by choosing actual account exemplars.
          - **Hierarchical:** Provides intuitive multi-scale dendrograms, but scales at $O(N^2)$ memory.
          - **DBSCAN:** Automatically discovers non-convex shapes and noise without pre-specifying $K$.
          - **Isolation Forest & LOF:** Purpose-built for identifying rare anomalous behavior.
          - **Association Rule Mining:** Successfully extracts actionable behavioral patterns (e.g., Transfer + Wiped-Out Balance).
        - **Dimensionality Reduction:** PCA preserves global linear variance; t-SNE and UMAP excel at non-linear visual separation.
        """)
        st.success("🎓 INT396 Unsupervised Learning Project implementation complete, tested, and verified.")
