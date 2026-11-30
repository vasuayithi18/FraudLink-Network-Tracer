"""
visualization/dimensionality_reduction.py
-----------------------------------------
Dimensionality reduction algorithms according to INT396 Unsupervised Learning Syllabus:
1. PCA (Principal Component Analysis):
   Linear projection technique that finds orthogonal directions (principal components)
   maximizing variance. Preserves global geometric data structure. Fast O(N * D * min(N, D)).
2. t-SNE (t-Distributed Stochastic Neighbor Embedding):
   Non-linear manifold technique that minimizes Kullback-Leibler divergence between
   neighborhood probability distributions in high-dim vs low-dim. Excels at preserving
   local neighborhood clusters.
3. UMAP (Uniform Manifold Approximation and Projection):
   Non-linear Riemannian geometry and fuzzy simplicial set approach. Preserves both local
   and more global manifold structure than t-SNE with faster scaling.
"""

from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Optional UMAP import with safe fallback
try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

COLOR_NORMAL = "#00F0FF"      # Cyan
COLOR_ANOMALY = "#FF3366"     # Red
COLOR_CLUSTER_SEQ = ["#00F0FF", "#38BDF8", "#818CF8", "#A78BFA", "#F472B6", "#34D399", "#FBBF24"]


def compute_pca(
    X: np.ndarray,
    n_components: int = 2,
    random_state: int = 42
) -> Dict[str, Any]:
    """Perform Principal Component Analysis."""
    pca = PCA(n_components=n_components, random_state=random_state)
    coords = pca.fit_transform(X)
    
    return {
        "coords": coords,
        "explained_variance": pca.explained_variance_ratio_,
        "total_variance_explained": float(np.sum(pca.explained_variance_ratio_)),
        "components": pca.components_,
        "model": pca
    }


def compute_tsne(
    X: np.ndarray,
    n_components: int = 2,
    perplexity: float = 30.0,
    max_samples: int = 1500,
    random_state: int = 42
) -> Dict[str, Any]:
    """Perform t-SNE manifold learning on account feature space."""
    N = len(X)
    if N > max_samples:
        np.random.seed(random_state)
        sample_indices = np.random.choice(N, size=max_samples, replace=False)
        X_sub = X[sample_indices]
        sampled = True
    else:
        sample_indices = np.arange(N)
        X_sub = X
        sampled = False
        
    safe_perp = min(perplexity, max(5.0, (len(X_sub) - 1) / 3.5))
    
    tsne = TSNE(
        n_components=n_components,
        perplexity=safe_perp,
        init="pca",
        learning_rate="auto",
        max_iter=800,
        random_state=random_state
    )
    coords_sub = tsne.fit_transform(X_sub)
    
    return {
        "coords": coords_sub,
        "sample_indices": sample_indices,
        "sampled": sampled,
        "perplexity": safe_perp,
        "kl_divergence": float(tsne.kl_divergence_) if hasattr(tsne, "kl_divergence_") else None
    }


def compute_umap(
    X: np.ndarray,
    n_components: int = 2,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    max_samples: int = 1500,
    random_state: int = 42
) -> Dict[str, Any]:
    """Perform UMAP manifold learning on account feature space."""
    N = len(X)
    if N > max_samples:
        np.random.seed(random_state)
        sample_indices = np.random.choice(N, size=max_samples, replace=False)
        X_sub = X[sample_indices]
        sampled = True
    else:
        sample_indices = np.arange(N)
        X_sub = X
        sampled = False
        
    if HAS_UMAP:
        reducer = umap.UMAP(
            n_components=n_components,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            random_state=random_state,
            compatibility_layout=True
        )
        coords_sub = reducer.fit_transform(X_sub)
    else:
        # Fallback to PCA if UMAP is not installed
        pca = PCA(n_components=n_components, random_state=random_state)
        coords_sub = pca.fit_transform(X_sub)
        
    return {
        "coords": coords_sub,
        "sample_indices": sample_indices,
        "sampled": sampled,
        "n_neighbors": n_neighbors,
        "min_dist": min_dist,
        "has_umap": HAS_UMAP
    }


def plot_dim_reduction_comparison(
    pca_data: Dict[str, Any],
    tsne_data: Dict[str, Any],
    umap_data: Dict[str, Any],
    account_ids: List[str],
    anomaly_flags: np.ndarray
) -> go.Figure:
    """
    Create a 3-panel comparative interactive Plotly figure comparing:
    1. PCA (Global Variance Linear Projection)
    2. t-SNE (Local Neighborhood Clustering)
    3. UMAP (Fuzzy Topological Manifold Representation)
    """
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=(
            f"1. PCA (Exp. Var: {pca_data['total_variance_explained']*100:.1f}%)",
            f"2. t-SNE (Perplexity: {tsne_data['perplexity']:.0f})",
            f"3. UMAP (Neighbors: {umap_data['n_neighbors']})"
        ),
        horizontal_spacing=0.05
    )
    
    # 1. PCA Trace
    pca_coords = pca_data["coords"]
    status_pca = ["Anomaly Candidate" if f == -1 else "Normal Account" for f in anomaly_flags]
    colors_pca = [COLOR_ANOMALY if f == -1 else COLOR_NORMAL for f in anomaly_flags]
    
    fig.add_trace(
        go.Scatter(
            x=pca_coords[:, 0],
            y=pca_coords[:, 1],
            mode="markers",
            marker=dict(size=5, color=colors_pca, opacity=0.8),
            text=[f"Acc: {acc}<br>{st}" for acc, st in zip(account_ids, status_pca)],
            hoverinfo="text",
            showlegend=False
        ),
        row=1, col=1
    )
    
    # 2. t-SNE Trace
    tsne_coords = tsne_data["coords"]
    sub_idx_tsne = tsne_data["sample_indices"]
    sub_accounts_tsne = [account_ids[i] for i in sub_idx_tsne]
    sub_flags_tsne = anomaly_flags[sub_idx_tsne]
    colors_tsne = [COLOR_ANOMALY if f == -1 else COLOR_NORMAL for f in sub_flags_tsne]
    
    fig.add_trace(
        go.Scatter(
            x=tsne_coords[:, 0],
            y=tsne_coords[:, 1],
            mode="markers",
            marker=dict(size=5, color=colors_tsne, opacity=0.8),
            text=[f"Acc: {acc}" for acc in sub_accounts_tsne],
            hoverinfo="text",
            showlegend=False
        ),
        row=1, col=2
    )
    
    # 3. UMAP Trace
    umap_coords = umap_data["coords"]
    sub_idx_umap = umap_data["sample_indices"]
    sub_accounts_umap = [account_ids[i] for i in sub_idx_umap]
    sub_flags_umap = anomaly_flags[sub_idx_umap]
    colors_umap = [COLOR_ANOMALY if f == -1 else COLOR_NORMAL for f in sub_flags_umap]
    
    fig.add_trace(
        go.Scatter(
            x=umap_coords[:, 0],
            y=umap_coords[:, 1],
            mode="markers",
            marker=dict(size=5, color=colors_umap, opacity=0.8),
            text=[f"Acc: {acc}" for acc in sub_accounts_umap],
            hoverinfo="text",
            showlegend=False
        ),
        row=1, col=3
    )
    
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#1E232F",
        plot_bgcolor="#131722",
        height=450,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    
    return fig


def plot_pca_vs_tsne_side_by_side(
    pca_data: Dict[str, Any],
    tsne_data: Dict[str, Any],
    account_ids: List[str],
    labels: np.ndarray,
    anomaly_flags: np.ndarray
) -> go.Figure:
    """Create a dual-panel side-by-side interactive Plotly figure comparing PCA vs t-SNE."""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            f"PCA Projection (Exp. Var: {pca_data['total_variance_explained']*100:.1f}%)",
            f"t-SNE Projection (Perplexity = {tsne_data['perplexity']:.0f})"
        ),
        horizontal_spacing=0.08
    )
    
    # PCA Panel
    pca_coords = pca_data["coords"]
    status_pca = ["Anomaly Candidate" if f == -1 else "Normal Account" for f in anomaly_flags]
    colors_pca = [COLOR_ANOMALY if f == -1 else COLOR_NORMAL for f in anomaly_flags]
    
    fig.add_trace(
        go.Scatter(
            x=pca_coords[:, 0],
            y=pca_coords[:, 1],
            mode="markers",
            marker=dict(size=6, color=colors_pca, opacity=0.8),
            text=[f"Acc: {acc}<br>Cluster: {lbl}<br>{st}" for acc, lbl, st in zip(account_ids, labels, status_pca)],
            hoverinfo="text",
            showlegend=False
        ),
        row=1, col=1
    )
    
    # t-SNE Panel
    tsne_coords = tsne_data["coords"]
    sub_idx = tsne_data["sample_indices"]
    sub_accounts = [account_ids[i] for i in sub_idx]
    sub_labels = labels[sub_idx]
    sub_flags = anomaly_flags[sub_idx]
    colors_tsne = [COLOR_ANOMALY if f == -1 else COLOR_NORMAL for f in sub_flags]
    
    fig.add_trace(
        go.Scatter(
            x=tsne_coords[:, 0],
            y=tsne_coords[:, 1],
            mode="markers",
            marker=dict(size=6, color=colors_tsne, opacity=0.8),
            text=[f"Acc: {acc}<br>Cluster: {lbl}" for acc, lbl in zip(sub_accounts, sub_labels)],
            hoverinfo="text",
            showlegend=False
        ),
        row=1, col=2
    )
    
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#1E232F",
        plot_bgcolor="#131722",
        height=420,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    
    return fig
