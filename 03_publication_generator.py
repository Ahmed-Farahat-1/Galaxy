# Author: Ahmed S. Farahat
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import umap
from sklearn.metrics import pairwise_distances
import cv2

# --- PATHS ---
BASE_DIR = r"g:/Paper Project/Selim Galaxies image/Selim Galaxies image/New_Work_For_Reviwer"
OUTPUT_DIR = os.path.join(BASE_DIR, "final_rebuttal")
IMAGES_DIR = os.path.join(BASE_DIR, "galaxy__images")
DATA_CSV = os.path.join(OUTPUT_DIR, "elite_gmm_clustered.csv")
PCA_NPY = os.path.join(OUTPUT_DIR, "elite_bottleneck_space.npy")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

os.makedirs(FIGURES_DIR, exist_ok=True)
MORPHO_COLS = ['C', 'A', 'S', 'Gini', 'M20']

def load_data():
    if not os.path.exists(DATA_CSV):
        raise FileNotFoundError("Clustered data not found. Please run scripts 01 and 02 first.")
    df = pd.read_csv(DATA_CSV)
    bottleneck_space = np.load(PCA_NPY)
    return df, bottleneck_space

def plot_umap(df, bottleneck_space):
    print("Generating High-Fidelity UMAP visual mapping...")
    reducer = umap.UMAP(n_components=2, random_state=42, min_dist=0.15)
    umap_coords = reducer.fit_transform(bottleneck_space)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    gmm_labels = df['gmm_label'].values
    noise_mask = (gmm_labels == -1)
    
    # Plot Noise
    ax.scatter(umap_coords[noise_mask, 0], umap_coords[noise_mask, 1], 
               c='gray', s=10, alpha=0.4, label='Transition/Noise', marker='x')
    
    # Plot GMM Core Clusters
    scatter = ax.scatter(umap_coords[~noise_mask, 0], umap_coords[~noise_mask, 1], 
                         c=gmm_labels[~noise_mask], cmap='tab10', s=15, alpha=0.8)
    
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Gaussian Mixture Probability Soft-Labels")
    
    ax.set_title("UMAP Layout: Elite PyTorch Multimodal Bottleneck Space", fontsize=16)
    out_path = os.path.join(FIGURES_DIR, "fig_1_elite_umap.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")

def plot_violins(df):
    print("Mapping Structural Density across Classes...")
    valid_df = df[df['gmm_label'] != -1]
    
    fig, axes = plt.subplots(1, 5, figsize=(22, 6))
    
    for i, col in enumerate(MORPHO_COLS):
        sns.violinplot(x='gmm_label', y=col, data=valid_df, ax=axes[i], palette="muted", inner="quartile")
        axes[i].set_title(f"Log-{col} Morphology Profile", fontsize=12)
        axes[i].set_xlabel("Elite GMM Class")
        
    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "fig_2_morpho_violins.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")

def plot_representatives(df, bottleneck_space):
    print("Constructing 4x4 Proof Matrices for Rebuttal...")
    labels = df['gmm_label'].values
    unique_labels = sorted(list(set(labels)))
    
    for cluster_id in unique_labels:
        # We also generate the noise one to prove it's transitioning/rejected
        cluster_mask = (labels == cluster_id)
        cluster_indices = np.where(cluster_mask)[0]
        
        if len(cluster_indices) == 0: continue
            
        cluster_bottleneck = bottleneck_space[cluster_mask]
        centroid = np.mean(cluster_bottleneck, axis=0).reshape(1, -1)
        
        dists = pairwise_distances(cluster_bottleneck, centroid).flatten()
        closest_idx_in_cluster = np.argsort(dists)[:16]
        closest_overall_idx = cluster_indices[closest_idx_in_cluster]
        
        fig, axes = plt.subplots(4, 4, figsize=(12, 12))
        axes = axes.flatten()
        
        title_tag = f"Elite Class {cluster_id} GMM Centroid" if cluster_id != -1 else "Transitional Rejection Matrix"
        
        for i, idx in enumerate(closest_overall_idx):
            row = df.iloc[idx]
            filename = row['filename']
            img_path = os.path.join(IMAGES_DIR, filename)
            
            if os.path.exists(img_path):
                img = cv2.imread(img_path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                axes[i].imshow(img)
                axes[i].set_title(f"Likelihood: {row['gmm_log_prob']:.1f}", fontsize=9)
            else:
                axes[i].text(0.5, 0.5, 'Image Unlinked', ha='center')
            axes[i].axis('off')
            
        for j in range(len(closest_overall_idx), 16):
            axes[j].axis('off')
            
        plt.suptitle(title_tag, fontsize=18)
        plt.tight_layout()
        out_path = os.path.join(FIGURES_DIR, f"fig_3_grid_class_{cluster_id}.png")
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"Saved: {out_path}")

def main():
    df, bottleneck_space = load_data()
    plot_umap(df, bottleneck_space)
    plot_violins(df)
    plot_representatives(df, bottleneck_space)
    
if __name__ == "__main__":
    main()
