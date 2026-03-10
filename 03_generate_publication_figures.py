# Author: Ahmed S. Farahat
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import umap
from sklearn.metrics import pairwise_distances
import cv2

BASE_DIR = r"g:/Paper Project/Selim Galaxies image/Selim Galaxies image/New_Work_For_Reviwer"
OUTPUT_DIR = os.path.join(BASE_DIR, "Manuscript_Revision_Results")
IMAGES_DIR = os.path.join(BASE_DIR, "galaxy__images")
DATA_CSV = os.path.join(OUTPUT_DIR, "robust_clustered_data.csv")
PCA_NPY = os.path.join(OUTPUT_DIR, "robust_pca_coords.npy")

def load_data():
    df = pd.read_csv(DATA_CSV)
    X_pca = np.load(PCA_NPY)
    return df, X_pca

def plot_umap(df, X_pca):
    print("Computing 2D UMAP exclusively for layout visual...")
    reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
    umap_coords = reducer.fit_transform(X_pca)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # KMeans Plot Mapping
    scatter1 = ax1.scatter(umap_coords[:, 0], umap_coords[:, 1], c=df['kmeans_label'], cmap='viridis', s=5, alpha=0.7)
    ax1.set_title("UMAP Projection (KMeans Context)", fontsize=14)
    ax1.set_xlabel("UMAP 1")
    ax1.set_ylabel("UMAP 2")
    cbar1 = plt.colorbar(scatter1, ax=ax1)
    cbar1.set_label("KMeans Label")
    
    # HDBSCAN Robustness Mapping
    hdbscan_labels = df['hdbscan_label'].values
    noise_mask = (hdbscan_labels == -1)
    ax2.scatter(umap_coords[noise_mask, 0], umap_coords[noise_mask, 1], c='lightgray', s=5, alpha=0.3, label='Noise')
    
    scatter2 = ax2.scatter(umap_coords[~noise_mask, 0], umap_coords[~noise_mask, 1], 
                           c=hdbscan_labels[~noise_mask], cmap='tab10', s=5, alpha=0.7)
    ax2.set_title("UMAP Projection (Robust HDBSCAN Label)", fontsize=14)
    ax2.set_xlabel("UMAP 1")
    ax2.set_ylabel("UMAP 2")
    cbar2 = plt.colorbar(scatter2, ax=ax2)
    cbar2.set_label("HDBSCAN Label")
    
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "fig_umap_projections.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Generated multi-panel UMAP graphic at {out_path}")

def plot_feature_distributions(df):
    morpho_cols = ['C', 'A', 'S', 'Gini', 'M20']
    
    # Neglect explicit noise representation here to demonstrate internal consistency of physical classes
    clustered_df = df[df['hdbscan_label'] != -1]
    
    fig, axes = plt.subplots(1, 5, figsize=(20, 5))
    
    for i, col in enumerate(morpho_cols):
        sns.violinplot(x='hdbscan_label', y=col, data=clustered_df, ax=axes[i], palette="Set2", inner="quartile")
        axes[i].set_title(f"Distribution of {col}")
        axes[i].set_xlabel("HDBSCAN Assigned Cluster")
        axes[i].set_ylabel(col)
        
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "fig_feature_distributions.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Generated morphological violin distribution chart at {out_path}")

def generate_representative_grids(df, X_pca):
    print("Generating representation grids corresponding to distances to centroids...")
    labels = df['hdbscan_label'].values
    unique_labels = sorted(list(set(labels)))
    
    for cluster_id in unique_labels:
        if cluster_id == -1: 
            continue
            
        cluster_mask = (labels == cluster_id)
        cluster_indices = np.where(cluster_mask)[0]
        
        if len(cluster_indices) == 0: continue
            
        cluster_pca = X_pca[cluster_mask]
        centroid = np.mean(cluster_pca, axis=0).reshape(1, -1)
        
        dists = pairwise_distances(cluster_pca, centroid).flatten()
        
        # Closest indexes formulation
        closest_idx_in_cluster = np.argsort(dists)[:16]
        closest_overall_idx = cluster_indices[closest_idx_in_cluster]
        
        fig, axes = plt.subplots(4, 4, figsize=(10, 10))
        axes = axes.flatten()
        
        for i, idx in enumerate(closest_overall_idx):
            row = df.iloc[idx]
            filename = row['filename']
            img_path = os.path.join(IMAGES_DIR, filename)
            
            if os.path.exists(img_path):
                img = cv2.imread(img_path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                axes[i].imshow(img)
                axes[i].set_title(f"Dist: {dists[closest_idx_in_cluster[i]]:.2f}", fontsize=8)
            else:
                axes[i].text(0.5, 0.5, 'Missing', ha='center')
            axes[i].axis('off')
            
        for j in range(len(closest_overall_idx), 16):
            axes[j].axis('off')
            
        plt.suptitle(f"Top Representative Candidates - Cluster {cluster_id}", fontsize=16)
        plt.tight_layout()
        out_path = os.path.join(OUTPUT_DIR, f"fig_representative_grid_cluster_{cluster_id}.png")
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"Saved representative topology matrix for Cluster {cluster_id}")

def main():
    if not os.path.exists(DATA_CSV) or not os.path.exists(PCA_NPY):
        print("Missing required output files. Execute the 02 script successfully previously.")
        return
        
    df, X_pca = load_data()
    plot_umap(df, X_pca)
    plot_feature_distributions(df)
    generate_representative_grids(df, X_pca)
    print("All publication-ready charts successfully generated.")

if __name__ == "__main__":
    main()
