# FraudLink: Unsupervised Learning (INT396)
**Academic Syllabus-Focused Financial Transaction Analysis & Pattern Discovery System**  
*Curriculum Year: 2026–2027*

A clean, beginner-friendly, academically aligned Streamlit dashboard designed specifically for **INT396 – Unsupervised Learning**. Demonstrates clustering paradigms, dimensionality reduction, anomaly detection, association rule mining, and intrinsic validation on financial transaction networks.

---

## 📚 6 Main Academic Modules

### 1. Overview
- **Executive Metrics:** Total transactions, analyzed accounts, volume in Local Currency Units (CU), and detected anomaly rates.
- **Dataset Information:** Synthetic mobile money transaction log (PaySim benchmark).
- **Core Visualizations:** Transaction distribution by type (PAYMENT, TRANSFER, CASH_OUT, CASH_IN, DEBIT) and continuous Isolation Forest anomaly score histogram.
- **Academic Disclaimer:** Clear clarification that unsupervised algorithms identify statistical anomaly candidates, not legally confirmed fraud.

### 2. Data Exploration & Preprocessing
- **Exploration & Cleaning:** Dataset preview, schema inspection, missing-value audit, duplicate detection, and 18-feature account aggregation.
- **Distance Metrics (INT396 Core Theory):**
  - **Euclidean Distance ($L_2$):** $d(\mathbf{u}, \mathbf{v}) = \sqrt{\sum (u_i - v_i)^2}$
  - **Manhattan Distance ($L_1$):** $d(\mathbf{u}, \mathbf{v}) = \sum |u_i - v_i|$
  - **Cosine Similarity:** $\text{Sim}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\| \|\mathbf{v}\|}$
  - *Interactive Account Distance Calculator:* Pairwise comparison between any two accounts across all three metrics.
- **StandardScaler & Scaling Impact:**
  - $z = \frac{x - \mu}{\sigma}$ (zero mean, unit variance).
  - *Live Experiment:* K-Means clustering before vs. after scaling, demonstrating how unscaled monetary numbers dominate centroids versus balanced behavioral features.

### 3. Clustering Analysis
- **K-Means:** Centroid-based clustering with Elbow curve (WCSS / Inertia) and Silhouette score analysis across $K=2..8$.
- **K-Medoids (PAM):** Partitioning Around Medoids choosing actual exemplar data points as centers; robust against monetary outliers; supports Euclidean, Manhattan, and Cosine metrics.
- **Hierarchical Agglomerative Clustering:** Multi-scale hierarchical merges supporting **Single, Complete, Average, and Ward** linkages, complete with an interactive dendrogram.
- **DBSCAN:** Density-based clustering isolating Core, Border, and Noise (outlier) points without pre-specifying $K$ ($\varepsilon$ and $MinPts$).
- **Comparative Benchmarking:** Intrinsic validation comparing Silhouette Score, Davies-Bouldin Index, and Calinski-Harabasz Index across all 4 algorithms.

### 4. Dimensionality Reduction
- **Principal Component Analysis (PCA):** Linear orthogonal projection maximizing global variance (scree plot and explained variance ratio).
- **t-SNE:** Non-linear manifold learning preserving local neighborhood probabilities (with interactive perplexity tuning).
- **UMAP:** Riemannian geometry and fuzzy simplicial sets preserving both local clusters and global continuum.
- **Side-by-Side 3-Way Comparison:** Interactive dual/triple-panel Plotly visualizer color-coded by anomaly status.
- **Theoretical Comparison & Limitations:** Detailed viva guide explaining mathematical bases, structure preserved, and drawbacks.

### 5. Anomaly & Pattern Detection
- **Isolation Forest & Local Outlier Factor (LOF):** Unsupervised outlier identification, ranking, and contamination tuning.
- **Feature Explainability Engine:** Decomposes top Z-score deviations explaining *why* an account was flagged (e.g. balance wipeout, extreme unidirectional outflow).
- **Association Rule Mining (ARM):**
  - Continuous-to-categorical discretization into behavioral baskets (`Type: TRANSFER`, `Amount: Jumbo (>1M)`, `Origin: WipedOut`, `Time: Night`).
  - **Apriori** and **FP-Growth** algorithms.
  - Evaluation on **Support**, **Confidence**, and **Lift**.
  - Interactive rule scatter visualization.
- **Lightweight Account Ego-Network:** Clean 1-hop interactive graph visualization centered on an investigated account.

### 6. Evaluation & Results
- **Master Comparison Table:** Unified benchmark comparing all 6 models (4 clustering + 2 anomaly).
- **Stability Analysis:** Evaluates K-Means consistency across 5 subsampled runs ($\mu \pm \sigma$ of Silhouette and DBI).
- **Ethics & Limitations:** Academic discussion on the absence of ground truth, false positive harm, and algorithmic fairness.
- **Project Conclusions:** Key takeaways and viva preparation summary.
- **Export:** One-click CSV export of model evaluation benchmarks.

---

## 🚀 How to Run the Project Locally

```powershell
# 1. Navigate to project directory
cd C:\Users\Murthy\FraudLink-Network-Tracer

# 2. Activate virtual environment
.\.venv\Scripts\activate

# 3. Launch the Streamlit application
streamlit run app.py
```

The application will open in your default browser at **`http://localhost:8501`**.

---

## 🧪 Running Automated Tests

Run the comprehensive pytest suite verifying all 6 academic modules:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

All 5 test suites pass with 100% coverage:
1. `test_app_pages.py`: Complete 6-section academic pipeline.
2. `test_phase1_2.py`: Dataset loading, cleaning, feature engineering, and scaling.
3. `test_phase3.py`: All 4 clustering algorithms, distance metrics, elbow curve, dendrogram, and stability.
4. `test_phase4.py`: Graph builder and ego-network visualization.

---

## 🎓 College Viva Preparation (INT396)

1. **Why do we aggregate transactions into account-level features?**
   *Single transactions only show instantaneous values. Financial crime (mule rings, structuring, layering) is an entity-level behavioral phenomenon across multiple transactions.*

2. **Why is `StandardScaler` mandatory for unsupervised clustering?**
   *Distance-based algorithms (K-Means, DBSCAN, Hierarchical, LOF) use Euclidean distance. Without standardization, monetary amounts (\$10 to \$1,000,000) would completely overwhelm transaction frequencies (1 to 10), blinding the model to transaction velocity and topology.*

3. **Why must `isFraud` never be an input feature during model training?**
   *Including ground truth labels in unsupervised models causes data leakage. Real-world financial systems must detect zero-day fraud patterns where labels do not exist yet.*

4. **What is the difference between PCA, t-SNE, and UMAP?**
   *PCA is a linear technique that preserves global variance along orthogonal eigenvectors. t-SNE is a non-linear manifold technique that preserves local probabilistic neighborhoods. UMAP preserves both local clusters and global continuum while scaling faster.*

---

## 🌐 Live Streamlit Cloud Deployment
**Public Deployment URL:** [https://fraudlink-network-tracer-bcjgt3jvlqhrixx4fxpcqg.streamlit.app/](https://fraudlink-network-tracer-bcjgt3jvlqhrixx4fxpcqg.streamlit.app/)
