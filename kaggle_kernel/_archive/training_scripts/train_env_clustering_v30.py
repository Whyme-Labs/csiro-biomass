"""
V30: Latent Environment Clustering (Domain Mixture Model)
=========================================================
Strategy: Environment shift (site/season/camera/species) is the pain, not view routing.

The idea: Different "environments" have different target distributions.
Instead of routing by view, we route by inferred environment.

Architecture:
1. Extract frozen DINO embeddings for all train images
2. Cluster into K "environments" (K≈6-12)
3. Train K small heads conditioned on environment ID (shared backbone)
4. At inference: predict environment via gate (softmax over clusters), blend heads

This is a domain mixture model that handles "unseen NSW-like regime" without
requiring metadata at test time.
"""

import modal
import os
import json
import gc
from pathlib import Path

# Modal configuration
app = modal.App("dinov2-v30-env-clustering")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = Path("/data")

# Image with dependencies
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.4.0",
        "torchvision==0.19.0",
        "timm",
        "pandas",
        "numpy",
        "scikit-learn",
        "Pillow",
        "opencv-python-headless",
        "tqdm",
        "einops",
    )
)

CONFIG = {
    "img_size": 518,
    "batch_size": 8,
    "epochs": 15,
    "lr": 1e-4,
    "weight_decay": 0.01,
    "n_folds": 5,
    "seed": 42,
    "n_clusters": 8,  # Number of environment clusters
    "gate_temp": 1.0,  # Temperature for environment gating
}


@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={"/data": vol},
    timeout=14400,  # 4 hours
)
def train_env_clustering_model():
    """Train the environment-clustered model."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import timm
    import cv2
    import numpy as np
    import pandas as pd
    from torch.utils.data import Dataset, DataLoader
    from sklearn.model_selection import KFold
    from sklearn.cluster import KMeans
    from sklearn.metrics import r2_score
    from tqdm import tqdm

    print("=" * 60)
    print("V30: Latent Environment Clustering")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load DINOv2 backbone for feature extraction
    print("\nLoading DINOv2-Large backbone...")
    backbone = timm.create_model(
        "vit_large_patch14_dinov2.lvd142m",
        pretrained=True,
        num_classes=0,
    )
    backbone = backbone.to(device).eval()
    print("Backbone loaded")

    # Load data
    train_csv = DATA_DIR / "train.csv"
    if not train_csv.exists():
        train_csv = Path("/kaggle/input/csiro-biomass/train.csv")
    train_df = pd.read_csv(train_csv)

    # Pivot to get targets per image
    targets_wide = train_df.pivot(
        index="image_path", columns="target_name", values="target"
    ).reset_index()

    print(f"Total images: {len(targets_wide)}")

    # Step 1: Extract features for clustering
    print("\nStep 1: Extracting features for environment clustering...")
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    IMG_SIZE = CONFIG["img_size"]

    all_features = []
    all_paths = []

    with torch.no_grad():
        for _, row in tqdm(targets_wide.iterrows(), total=len(targets_wide), desc="Extracting features"):
            img_path = row["image_path"]

            # Load image - image_path is like "train/ID123.jpg"
            full_path = str(DATA_DIR / img_path)

            img = cv2.imread(full_path)
            if img is None:
                print(f"WARNING: Could not load {full_path}")
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = img.astype(np.float32) / 255.0
            img = (img - mean) / std
            img = img.transpose(2, 0, 1)

            x = torch.from_numpy(img).float().unsqueeze(0).to(device)
            feat = backbone(x).cpu().numpy().squeeze()

            all_features.append(feat)
            all_paths.append(img_path)

    all_features = np.array(all_features)
    print(f"Features shape: {all_features.shape}")

    # Step 2: Cluster environments
    print(f"\nStep 2: Clustering into {CONFIG['n_clusters']} environments...")
    kmeans = KMeans(n_clusters=CONFIG["n_clusters"], random_state=CONFIG["seed"], n_init=10)
    cluster_labels = kmeans.fit_predict(all_features)

    # Create mapping from image path to cluster
    path_to_cluster = {path: int(label) for path, label in zip(all_paths, cluster_labels)}

    # Analyze clusters
    cluster_sizes = np.bincount(cluster_labels)
    print(f"Cluster sizes: {cluster_sizes}")

    # Free memory
    del backbone, all_features
    gc.collect()
    torch.cuda.empty_cache()

    # Dataset class
    class BiomassDataset(Dataset):
        def __init__(self, df, path_to_cluster, img_size=518, augment=False):
            self.df = df.reset_index(drop=True)
            self.path_to_cluster = path_to_cluster
            self.img_size = img_size
            self.augment = augment
            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = row["image_path"]

            # Load image - image_path is like "train/ID123.jpg"
            full_path = str(DATA_DIR / img_path)

            img = cv2.imread(full_path)
            if img is None:
                print(f"WARNING: Could not load {full_path}")
                img = np.zeros((self.img_size, self.img_size, 3), dtype=np.float32)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            if self.augment:
                if np.random.rand() > 0.5:
                    img = cv2.flip(img, 1)

            img = cv2.resize(img, (self.img_size, self.img_size))
            img = img.astype(np.float32) / 255.0
            img = (img - self.mean) / self.std
            img = img.transpose(2, 0, 1)

            # Targets
            targets = torch.tensor([
                row["Dry_Clover_g"],
                row["Dry_Dead_g"],
                row["Dry_Green_g"],
                row["GDM_g"],
                row["Dry_Total_g"],
            ], dtype=torch.float32)

            # Environment cluster
            cluster = self.path_to_cluster.get(img_path, 0)

            return {
                "image": torch.from_numpy(img).float(),
                "targets": targets,
                "cluster": torch.tensor(cluster, dtype=torch.long),
            }

    # Model with environment-conditioned heads
    class EnvClusterModel(nn.Module):
        def __init__(self, n_clusters=8, backbone_name="vit_large_patch14_dinov2.lvd142m"):
            super().__init__()

            self.n_clusters = n_clusters

            # Frozen DINOv2 backbone
            self.backbone = timm.create_model(
                backbone_name,
                pretrained=True,
                num_classes=0,
            )
            for param in self.backbone.parameters():
                param.requires_grad = False

            feat_dim = 1024

            # Environment gate (predicts cluster from features)
            self.env_gate = nn.Sequential(
                nn.Linear(feat_dim, 256),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(256, n_clusters),
            )

            # K environment-specific heads
            self.env_heads = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(feat_dim, 256),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(256, 5),  # 5 targets
                )
                for _ in range(n_clusters)
            ])

            # Shared head (for stability)
            self.shared_head = nn.Sequential(
                nn.Linear(feat_dim, 512),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(512, 5),
            )

        def forward(self, x, return_gate=False):
            # Extract features
            with torch.no_grad():
                feat = self.backbone(x)

            # Environment gate
            gate_logits = self.env_gate(feat) / CONFIG["gate_temp"]
            gate_probs = F.softmax(gate_logits, dim=1)  # [B, K]

            # Get predictions from each environment head
            env_preds = torch.stack([head(feat) for head in self.env_heads], dim=1)  # [B, K, 5]

            # Weighted combination based on gate
            gated_pred = (gate_probs.unsqueeze(-1) * env_preds).sum(dim=1)  # [B, 5]

            # Shared prediction
            shared_pred = self.shared_head(feat)  # [B, 5]

            # Final: blend gated and shared
            final_pred = 0.7 * gated_pred + 0.3 * shared_pred

            # Apply softplus for positive outputs
            final_pred = F.softplus(final_pred)

            if return_gate:
                return final_pred, gate_logits
            return final_pred

    # Training loop
    torch.manual_seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])

    kf = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])

    all_results = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(targets_wide)):
        print(f"\n{'='*60}")
        print(f"Fold {fold}")
        print(f"{'='*60}")

        train_data = targets_wide.iloc[train_idx]
        val_data = targets_wide.iloc[val_idx]

        train_dataset = BiomassDataset(train_data, path_to_cluster, CONFIG["img_size"], augment=True)
        val_dataset = BiomassDataset(val_data, path_to_cluster, CONFIG["img_size"], augment=False)

        train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=4)
        val_loader = DataLoader(val_dataset, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=4)

        # Model
        model = EnvClusterModel(n_clusters=CONFIG["n_clusters"]).to(device)

        # Train only the heads and gate
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG["epochs"])

        best_r2 = -float("inf")
        best_model_state = None

        for epoch in range(CONFIG["epochs"]):
            # Training
            model.train()
            train_losses = []

            for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{CONFIG['epochs']}"):
                images = batch["image"].to(device)
                targets = batch["targets"].to(device)
                clusters = batch["cluster"].to(device)

                optimizer.zero_grad()

                pred, gate_logits = model(images, return_gate=True)

                # Prediction loss
                loss_pred = F.mse_loss(pred, targets)

                # Gate supervision (encourage matching true cluster)
                loss_gate = F.cross_entropy(gate_logits, clusters)

                # Combined loss
                loss = loss_pred + 0.1 * loss_gate

                loss.backward()
                optimizer.step()

                train_losses.append(loss.item())

            scheduler.step()

            # Validation
            model.eval()
            all_preds = []
            all_targets = []

            with torch.no_grad():
                for batch in val_loader:
                    images = batch["image"].to(device)
                    targets = batch["targets"]

                    pred = model(images)
                    all_preds.append(pred.cpu().numpy())
                    all_targets.append(targets.numpy())

            all_preds = np.concatenate(all_preds)
            all_targets = np.concatenate(all_targets)

            # Compute R² for each target
            target_names = ["clover", "dead", "green", "gdm", "total"]
            r2_scores = {}
            for i, name in enumerate(target_names):
                r2 = r2_score(all_targets[:, i], all_preds[:, i])
                r2_scores[name] = r2

            mean_r2 = np.mean(list(r2_scores.values()))
            mean_loss = np.mean(train_losses)

            print(f"Epoch {epoch+1}: Loss={mean_loss:.4f}, Val R²={mean_r2:.4f}")
            print(f"  Details: {r2_scores}")

            if mean_r2 > best_r2:
                best_r2 = mean_r2
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                print(f"  -> New best R²: {best_r2:.4f}")

        # Save best model
        save_path = DATA_DIR / f"env_cluster_v30_fold{fold}.pth"
        torch.save(best_model_state, save_path)
        vol.commit()
        print(f"Saved fold {fold} model with R²={best_r2:.4f}")

        all_results.append({"fold": fold, "best_r2": best_r2})

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Save cluster info
    cluster_file = DATA_DIR / "env_clusters_v30.json"
    with open(cluster_file, "w") as f:
        json.dump(path_to_cluster, f)
    vol.commit()

    # Summary
    mean_cv = np.mean([r["best_r2"] for r in all_results])
    print(f"\n{'='*60}")
    print(f"FINAL CV R²: {mean_cv:.4f}")
    print(f"{'='*60}")

    results_file = DATA_DIR / "env_cluster_v30_results.json"
    with open(results_file, "w") as f:
        json.dump({
            "mean_cv": mean_cv,
            "fold_results": all_results,
            "config": CONFIG,
        }, f, indent=2)
    vol.commit()

    return mean_cv, all_results


@app.local_entrypoint()
def main():
    """Run environment clustering model training."""
    print("V30: Latent Environment Clustering")
    print("=" * 60)

    mean_cv, results = train_env_clustering_model.remote()

    print("\n" + "=" * 60)
    print(f"Training complete! Mean CV R²: {mean_cv:.4f}")
    print("=" * 60)
