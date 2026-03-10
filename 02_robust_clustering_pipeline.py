# Author: Ahmed S. Farahat
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import hdbscan
import matplotlib.pyplot as plt
import cv2

# Paths
BASE_DIR = r"g:/Paper Project/Selim Galaxies image/Selim Galaxies image/New_Work_For_Reviwer"
DEEP_FEATURES_PATH = os.path.join(BASE_DIR, "galaxy_features_strong.npy")
IMAGE_PATHS_PATH = os.path.join(BASE_DIR, "galaxy_image_paths_strong.npy")
MORPHO_FEATURES_PATH = os.path.join(BASE_DIR, "cas_gini_m20.csv")
IMAGES_DIR = os.path.join(BASE_DIR, "galaxy__images")
OUTPUT_DIR = os.path.join(BASE_DIR, "Manuscript_Revision_Results")

os.makedirs(OUTPUT_DIR, exist_ok=True)

def match_data():
    """
    Loads features, merges on path, and drops extreme artifacts.
    """
    deep_features = np.load(DEEP_FEATURES_PATH)
    image_paths = np.load(IMAGE_PATHS_PATH, allow_pickle=True)
    morpho_df = pd.read_csv(MORPHO_FEATURES_PATH)
    
    morpho_df['filename'] = morpho_df['path'].apply(lambda x: os.path.basename(x))
    
    deep_df = pd.DataFrame(deep_features)
    deep_df['filename'] = [os.path.basename(p) for p in image_paths]
    
    merged_df = pd.merge(deep_df, morpho_df, on='filename', how='inner')
    
    # Task 3: Data Quality Filtering
    initial_len = len(merged_df)
    
    # 1. Drop NaNs
    morpho_cols = ['C', 'A', 'S', 'Gini', 'M20']
    merged_df = merged_df.dropna(subset=morpho_cols)
    nan_drops = initial_len - len(merged_df)
    
    # 2. Filter physical artifacts
    # Boundaries: Valid concentration (C > 0 and C <= 7), valid asymmetry (-0.5 to 1.5).
    valid_mask = (
        (merged_df['C'] > 0) & (merged_df['C'] <= 7) &
        (merged_df['A'] >= -0.5) & (merged_df['A'] <= 1.5) & 
        (merged_df['S'] >= -0.5) & (merged_df['S'] <= 1.5)
    )
    filtered_df = merged_df[valid_mask].copy()
    artifact_drops = len(merged_df) - len(filtered_df)
    
    print(f"Dropped {nan_drops} invalid/NaN samples.")
    print(f"Dropped {artifact_drops} morphological artifact outliers.")
    print(f"Remaining valid physical samples: {len(filtered_df)}")
    
    # Persist column names logically
    deep_cols = [col for col in filtered_df.columns if isinstance(col, int) or str(col).isdigit()]
    
    return filtered_df, deep_cols, morpho_cols

def prepare_multimodal_space(df, deep_cols, morpho_cols):
    """
    Standardizes and runs PCA directly without UMAP corruption for the target Latent Space.
    """
    X_deep = StandardScaler().fit_transform(df[deep_cols].values)
    X_morpho = StandardScaler().fit_transform(df[morpho_cols].values)
    
    X_fused = np.hstack((X_deep, X_morpho))
    pca = PCA(n_components=0.95, random_state=42)
    X_pca = pca.fit_transform(X_fused)
    
    print(f"PCA preserved 95% variance reducing dimensionality to {X_pca.shape[1]} dims.")
    return X_pca

def perform_clustering(X_pca, df):
    """
    Applies algorithms on stable PCA coordinates to drastically minimize noise.
    """
    print("Running KMeans (k=3)...")
    kmeans = KMeans(n_clusters=3, random_state=42, n_init='auto')
    df['kmeans_label'] = kmeans.fit_predict(X_pca)
    
    print("Running HDBSCAN (Tuned for < 15% noise)...")
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=25,        # Accommodates smaller viable structures
        min_samples=10,             # Bridges sparse zones inherently
        cluster_selection_epsilon=0.6, # Merging threshold boost
        metric='euclidean'
    )
    df['hdbscan_label'] = clusterer.fit_predict(X_pca)
    
    n_noise = np.sum(df['hdbscan_label'] == -1)
    noise_ratio = n_noise / len(df)
    print(f"HDBSCAN Noise Fraction: {noise_ratio:.2%}")
    print(f"HDBSCAN Active Formed Clusters: {len(set(df['hdbscan_label'])) - (1 if -1 in df['hdbscan_label'].values else 0)}")
    
    return df, X_pca

def save_noise_grid(df):
    """
    Saves a 4x4 sample image matrix of the rejected (Noise) cluster to justify exclusion visually.
    """
    noise_df = df[df['hdbscan_label'] == -1]
    if len(noise_df) == 0:
        print("No noise generated.")
        return
    
    sample_size = min(16, len(noise_df))
    sample_df = noise_df.sample(n=sample_size, random_state=42)
    
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    axes = axes.flatten()
    
    for i, (_, row) in enumerate(sample_df.iterrows()):
        filename = row['filename']
        img_path = os.path.join(IMAGES_DIR, filename)
        
        if os.path.exists(img_path):
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[i].imshow(img)
            axes[i].set_title(f"A={row['A']:.2f}, C={row['C']:.2f}", fontsize=8)
        else:
            axes[i].text(0.5, 0.5, 'Image Missing', ha='center')
        axes[i].axis('off')
        
    for j in range(sample_size, 16):
        axes[j].axis('off')
        
    plt.suptitle("HDBSCAN Noise Elements Justification Grid", fontsize=16)
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "hdbscan_noise_justification.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved physical justification layout (Noise/Artifact instances) to {out_path}")

def main():
    df, deep_cols, morpho_cols = match_data()
    X_pca = prepare_multimodal_space(df, deep_cols, morpho_cols)
    df, X_pca = perform_clustering(X_pca, df)
    
    # Save the strictly computed framework metadata and arrays
    out_csv = os.path.join(OUTPUT_DIR, "robust_clustered_data.csv")
    df.to_csv(out_csv, index=False)
    np.save(os.path.join(OUTPUT_DIR, "robust_pca_coords.npy"), X_pca)
    
    save_noise_grid(df)
    print("Robust Clustering Pipeline Execution Completed.")

if __name__ == "__main__":
    main()
