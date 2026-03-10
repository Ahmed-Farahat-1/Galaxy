# Author: Ahmed S. Farahat
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score

# --- PATHS ---
BASE_DIR = r"g:/Paper Project/Selim Galaxies image/Selim Galaxies image/New_Work_For_Reviwer"
OUTPUT_DIR = os.path.join(BASE_DIR, "final_rebuttal")
DATA_CSV = os.path.join(OUTPUT_DIR, "purged_clean_dataset.csv")

MORPHO_COLS = ['C', 'A', 'S', 'Gini', 'M20']
# MAE Hyperparameters
BOTTLENECK_DIM = 64
EPOCHS = 150
BATCH_SIZE = 256
LR = 1e-3

class MultimodalAutoencoder(nn.Module):
    def __init__(self, deep_dim, morpho_dim, hidden_dim=256, bottleneck_dim=64):
        super(MultimodalAutoencoder, self).__init__()
        
        input_dim = deep_dim + morpho_dim
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim // 2, bottleneck_dim)
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, input_dim)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return encoded, decoded

def prepare_tensors(df):
    deep_cols = [col for col in df.columns if isinstance(col, int) or str(col).isdigit()]
    
    # Scale both modalities independently before putting into the network
    X_deep = StandardScaler().fit_transform(df[deep_cols].values)
    X_morpho = StandardScaler().fit_transform(df[MORPHO_COLS].values)
    
    X_fused = np.hstack((X_deep, X_morpho)).astype(np.float32)
    return torch.tensor(X_fused), len(deep_cols), len(MORPHO_COLS)

def train_mae(X_tensor, deep_dim, morpho_dim):
    print(f"\n[1/3] Initializing PyTorch Multimodal Autoencoder...")
    print(f"Deep Features: {deep_dim} | Morpho Features: {morpho_dim} | Bottleneck: {BOTTLENECK_DIM}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultimodalAutoencoder(deep_dim, morpho_dim, bottleneck_dim=BOTTLENECK_DIM).to(device)
    
    dataset = TensorDataset(X_tensor, X_tensor)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4) # AdamW helps prevent overfitting
    
    model.train()
    print(f"Training for {EPOCHS} epochs on {device}...")
    
    for epoch in range(EPOCHS):
        total_loss = 0
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            _, decoded = model(data)
            loss = criterion(decoded, target)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        if (epoch + 1) % 50 == 0:
            print(f"Epoch [{epoch+1}/{EPOCHS}] | Loss: {total_loss/len(loader):.4f}")
            
    # Extract robust bottleneck
    model.eval()
    with torch.no_grad():
        bottleneck, _ = model(X_tensor.to(device))
    
    return bottleneck.cpu().numpy()

def optimal_gmm_clustering(bottleneck_space, df):
    print("\n[2/3] Resolving topology with probabilistic GMM...")
    
    # We will compute the intrinsic logic for k=3 (Morphological Standard), but track validity
    gmm = GaussianMixture(n_components=3, covariance_type='full', n_init=10, random_state=42)
    labels = gmm.fit_predict(bottleneck_space)
    
    # Calculate GMM Log-Likelihoods per point
    log_probs = gmm.score_samples(bottleneck_space)
    
    # Absolute Outlier Rejection: Drop the bottom 2% of the probability density as "Transitional/Noise"
    threshold = np.percentile(log_probs, 2)
    
    final_labels = labels.copy()
    final_labels[log_probs < threshold] = -1  # Explicit transition assignment
    
    sil = silhouette_score(bottleneck_space[final_labels != -1], final_labels[final_labels != -1])
    db = davies_bouldin_score(bottleneck_space[final_labels != -1], final_labels[final_labels != -1])
    
    print(f"GMM Active Clusters: 3")
    print(f"GMM Outlier Transition Fraction (log_prob filtering): {np.sum(final_labels == -1) / len(final_labels):.2%}")
    print(f"MAE bottleneck Silhouette Validation: {sil:.4f}")
    print(f"MAE bottleneck Davies-Bouldin: {db:.4f}")
    
    df['gmm_label'] = final_labels
    df['gmm_log_prob'] = log_probs
    
    return df, bottleneck_space

def save_outputs(df, bottleneck_space):
    print("\n[3/3] Exporting Elite Latent Representations...")
    out_csv = os.path.join(OUTPUT_DIR, "elite_gmm_clustered.csv")
    out_npy = os.path.join(OUTPUT_DIR, "elite_bottleneck_space.npy")
    
    df.to_csv(out_csv, index=False)
    np.save(out_npy, bottleneck_space)
    print(f"Outputs serialized successfully to {OUTPUT_DIR}")

def main():
    if not os.path.exists(DATA_CSV):
        print("Run 01_data_purge_and_ablation.py first!")
        return
        
    df = pd.read_csv(DATA_CSV)
    X_tensor, deep_dim, morpho_dim = prepare_tensors(df)
    
    bottleneck_space = train_mae(X_tensor, deep_dim, morpho_dim)
    df, bottleneck_space = optimal_gmm_clustering(bottleneck_space, df)
    save_outputs(df, bottleneck_space)

if __name__ == "__main__":
    main()
