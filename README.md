# Unsupervised Multimodal Deep Learning for Galaxy Morphology Taxonomy

## Abstract and Overview

This repository contains the PyTorch and Scikit-learn implementation of an unsupervised pipeline that fuses deep visual features (ConvNeXt + EfficientNet) with classical morphological parameters (CAS, Gini, M20) using a 64-D Multimodal Autoencoder (MAE) and a probabilistic Gaussian Mixture Model (GMM). To ensure high-quality physical data, the pipeline includes a rigorous Data Purging module leveraging Isolation Forests to remove anomalies and structural outliers. It further validates structural cluster assignments via Proxy External Validation against astronomical heuristic boundaries, achieving purely unsupervised clustering without reliance on explicit human labels.

## Repository Structure

```text
Galaxy_Morphology_MAE_GMM_Repo/
├── 01_data_purge_and_ablation.py          # Isolation Forest data purging and ablation benchmarking
├── 01_ablation_and_baselines.py           # Additional baseline comparisons and evaluations
├── 02_autoencoder_and_gmm.py              # Main 64-D Multimodal Autoencoder (MAE) and GMM clustering
├── 02_robust_clustering_pipeline.py       # Robust configuration and outlier management for clusters
├── 03_generate_publication_figures.py     # High-quality visualization and metric derivations
├── 03_publication_generator.py            # Automates secondary paper figure plotting
├── 04_proxy_external_validation.py        # Proxy Ground Truth mapping and matrix derivations
├── 05_generate_native_rebuttal.py         # Generation of evaluation statistics for rebuttals
├── 05_generate_rebuttal_doc.py            # Documentation compilation mapping metrics to reviews
├── 06_generate_complexity_proof.py        # Performance and complexity validation
├── galaxy_final.py                        # Supporting scripts for end-to-end execution
└── requirements.txt                       # Automatically derived full dependencies
```

## Requirements

Core libraries required to run this repository include:
- `torch` (PyTorch)
- `scikit-learn`
- `pandas`
- `matplotlib`
- `seaborn`

Please install all dependencies using the provided `requirements.txt`:
```bash
pip install -r requirements.txt
```

## Execution Pipeline

Follow this brief 1-2-3 step guide to reproduce the full pipeline end-to-end:

**1. Data Purging & Preprocessing:**
Run the data purging scripts to apply strict physical filtering on classical morphological properties and filter anomalies.
```bash
python 01_data_purge_and_ablation.py
```

**2. Autoencoder Optimization & GMM Clustering:**
Train the true hybrid 64-D Multimodal Autoencoder from fused features, followed by probabilistic assignment via the GMM.
```bash
python 02_autoencoder_and_gmm.py
```

**3. External Validation & Publication Visualizations:**
Calculate proxy optimization alignments and generate final paper-ready illustrations (UMAP mappings, violin distributions).
```bash
python 04_proxy_external_validation.py
python 03_generate_publication_figures.py
```

## Citation

If you use this code in your research, please cite our paper:
> Selim, Farahat, et al. 2026. "Unsupervised Multimodal Deep Learning for Galaxy Morphology Taxonomy". *Supplementary Material Repository.*
