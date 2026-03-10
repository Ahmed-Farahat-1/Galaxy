# Author: Ahmed S. Farahat
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score

# --- CONSTANTS & PATHS ---
BASE_DIR = r"g:/Paper Project/Selim Galaxies image/Selim Galaxies image/New_Work_For_Reviwer"
DEEP_FEATURES_PATH = os.path.join(BASE_DIR, "galaxy_features_strong.npy")
IMAGE_PATHS_PATH = os.path.join(BASE_DIR, "galaxy_image_paths_strong.npy")
MORPHO_FEATURES_PATH = os.path.join(BASE_DIR, "cas_gini_m20.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "final_rebuttal")

os.makedirs(OUTPUT_DIR, exist_ok=True)
MORPHO_COLS = ['C', 'A', 'S', 'Gini', 'M20']

def load_and_merge():
    print("[1/4] Loading Data...")
    deep_features = np.load(DEEP_FEATURES_PATH)
    image_paths = np.load(IMAGE_PATHS_PATH, allow_pickle=True)
    morpho_df = pd.read_csv(MORPHO_FEATURES_PATH)
    
    morpho_df['filename'] = morpho_df['path'].apply(lambda x: os.path.basename(x))
    deep_df = pd.DataFrame(deep_features)
    deep_df['filename'] = [os.path.basename(p) for p in image_paths]
    
    merged_df = pd.merge(deep_df, morpho_df, on='filename', how='inner')
    return merged_df, [col for col in deep_df.columns if isinstance(col, int) or str(col).isdigit()]

def strict_data_purge(df):
    print(f"\n[2/4] Strict Data Purge Pipeline (Starting Samples: {len(df)})")
    
    # Drop NaNs
    df = df.dropna(subset=MORPHO_COLS).copy()
    print(f" Samples after NaN Drop: {len(df)}")
    
    # Standard Physical Validations
    valid_mask = (
        (df['C'] >= 1.0) & (df['C'] <= 7.0) &
        (df['A'] >= -0.5) & (df['A'] <= 1.5) &
        (df['S'] >= -0.5) & (df['S'] <= 1.5)
    )
    df = df[valid_mask].copy()
    print(f" Samples after Physical Constraints (C>1, C<7, A,S within range): {len(df)}")
    
    # Statistically Identifiable Outliers via Isolation Forest (Morphology only)
    iso_forest = IsolationForest(contamination=0.01, random_state=42)  # Reject absolute top 1% weirdest shapes
    outliers = iso_forest.fit_predict(df[MORPHO_COLS].values)
    df = df[outliers == 1].copy()
    
    print(f" Samples after Isolation Forest Morphology Isolation: {len(df)}")
    
    df.to_csv(os.path.join(OUTPUT_DIR, "purged_clean_dataset.csv"), index=False)
    return df

def ablation_study(df, deep_cols):
    print("\n[3/4] Preparing Ablation Matracies...")
    
    X_deep = StandardScaler().fit_transform(df[deep_cols].values)
    X_morpho = StandardScaler().fit_transform(df[MORPHO_COLS].values)
    
    # Deep baseline (PCA to standardized density)
    pca_deep = PCA(n_components=0.95, random_state=42)
    X_rel_deep = pca_deep.fit_transform(X_deep)
    
    # Morpho baseline (Already scaled appropriately)
    X_rel_morpho = X_morpho
    
    # Standard Concatenation Fusion Baseline
    X_fused = np.hstack((X_deep, X_morpho))
    pca_fused = PCA(n_components=0.95, random_state=42)
    X_rel_fused = pca_fused.fit_transform(X_fused)
    
    return [
        ("Deep Features Only (PCA 95%)", X_rel_deep),
        ("Morphological Features Only", X_rel_morpho),
        ("Simple Concatenation Fusion (PCA 95%)", X_rel_fused)
    ]

def evaluate_and_export(architectures):
    print("\n[4/4] Executing Baseline GMM Profiling...")
    results = []
    
    for name, X in architectures:
        gmm = GaussianMixture(n_components=3, covariance_type='full', random_state=42)
        labels = gmm.fit_predict(X)
        
        sil = silhouette_score(X, labels)
        db = davies_bouldin_score(X, labels)
        
        results.append({
            "Modality": name,
            "Silhouette Score (Higher is Better)": round(sil, 4),
            "Davies-Bouldin (Lower is Better)": round(db, 4)
        })
        
    res_df = pd.DataFrame(results)
    out_csv = os.path.join(OUTPUT_DIR, "ablation_metrics_baseline.csv")
    res_df.to_csv(out_csv, index=False)
    
    print("Baseline Metrics Calculated:")
    print(res_df.to_markdown(index=False))

def main():
    merged_df, deep_cols = load_and_merge()
    clean_df = strict_data_purge(merged_df)
    architectures = ablation_study(clean_df, deep_cols)
    evaluate_and_export(architectures)

if __name__ == "__main__":
    main()
