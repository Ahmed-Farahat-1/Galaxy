# Author: Ahmed S. Farahat
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# Paths
BASE_DIR = r"g:/Paper Project/Selim Galaxies image/Selim Galaxies image/New_Work_For_Reviwer"
DEEP_FEATURES_PATH = os.path.join(BASE_DIR, "galaxy_features_strong.npy")
IMAGE_PATHS_PATH = os.path.join(BASE_DIR, "galaxy_image_paths_strong.npy")
MORPHO_FEATURES_PATH = os.path.join(BASE_DIR, "cas_gini_m20.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "Manuscript_Revision_Results")

os.makedirs(OUTPUT_DIR, exist_ok=True)

def match_data():
    """
    Loads Deep and Morphological features, extracts standard filenames to merge on
    ensuring 1-to-1 correspondence.
    """
    deep_features = np.load(DEEP_FEATURES_PATH)
    image_paths = np.load(IMAGE_PATHS_PATH, allow_pickle=True)
    morpho_df = pd.read_csv(MORPHO_FEATURES_PATH)
    
    # Standardize path names to extract filenames for merging
    morpho_df['filename'] = morpho_df['path'].apply(lambda x: os.path.basename(x))
    
    deep_df = pd.DataFrame(deep_features)
    deep_df['filename'] = [os.path.basename(p) for p in image_paths]
    
    # Merge them to ensure 1-to-1 correspondence
    merged_df = pd.merge(deep_df, morpho_df, on='filename', how='inner')
    
    # Drop rows with NaN in morpho features
    morpho_cols = ['C', 'A', 'S', 'Gini', 'M20']
    merged_df = merged_df.dropna(subset=morpho_cols)
    
    return merged_df, morpho_cols

def clean_and_prepare(merged_df, morpho_cols):
    """
    Generates three robust feature spaces for baselining.
    """
    deep_cols = [col for col in merged_df.columns if isinstance(col, int) or str(col).isdigit()]
    
    X_deep = merged_df[deep_cols].values
    X_morpho = merged_df[morpho_cols].values
    
    # Space 1: Deep Features Scaled
    scaler_deep = StandardScaler()
    X_deep_scaled = scaler_deep.fit_transform(X_deep)
    
    # Space 2: Morphological Features Scaled
    scaler_morpho = StandardScaler()
    X_morpho_scaled = scaler_morpho.fit_transform(X_morpho)
    
    # Space 3: Multimodal Fused + PCA (95% variance)
    X_fused = np.hstack((X_deep_scaled, X_morpho_scaled))
    pca = PCA(n_components=0.95, random_state=42)
    X_fused_pca = pca.fit_transform(X_fused)
    
    return X_deep_scaled, X_morpho_scaled, X_fused_pca

def evaluate_clustering(X, name):
    """
    Runs KMeans and calculates 3 validation metrics.
    """
    kmeans = KMeans(n_clusters=3, random_state=42, n_init='auto')
    labels = kmeans.fit_predict(X)
    
    sil = silhouette_score(X, labels)
    db = davies_bouldin_score(X, labels)
    ch = calinski_harabasz_score(X, labels)
    
    return {"Feature Space": name, "Silhouette": sil, "Davies-Bouldin": db, "Calinski-Harabasz": ch}

def main():
    print("Loading and matching data...")
    merged_df, morpho_cols = match_data()
    print(f"Matched {len(merged_df)} samples.")
    
    X_deep_scaled, X_morpho_scaled, X_fused_pca = clean_and_prepare(merged_df, morpho_cols)
    
    print("Evaluating Deep Features...")
    res_deep = evaluate_clustering(X_deep_scaled, "Deep Features Only")
    
    print("Evaluating Morphological Features...")
    res_morpho = evaluate_clustering(X_morpho_scaled, "Morphological Features Only")
    
    print("Evaluating Multimodal Features (PCA)...")
    res_fused = evaluate_clustering(X_fused_pca, "Multimodal Fusion (PCA 95%)")
    
    # Tabulate and Save
    results_df = pd.DataFrame([res_deep, res_morpho, res_fused])
    output_csv = os.path.join(OUTPUT_DIR, "ablation_study_results.csv")
    results_df.to_csv(output_csv, index=False)
    
    print(f"\nResults saved to {output_csv}")
    print(results_df.to_markdown(index=False))

if __name__ == "__main__":
    main()
