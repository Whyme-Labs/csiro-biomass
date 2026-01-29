"""
V29: Dirichlet Composition + LogNormal Total (Structured Latent Model)
======================================================================
Strategy: Model the STRUCTURE of the problem, not just raw regression.

Components compete for space: Total ≈ Green + Dead + Clover

Architecture:
- Head A → μ, σ (Total biomass as LogNormal)
- Head B → log(α_g), log(α_d), log(α_c) (Dirichlet concentrations)
- Final: y_i = Total × (α_i / Σα)

Loss:
- NLL_LogNormal(Total) + NLL_Dirichlet(proportions) + BCE_clover(zero-inflated)

Hurdle for Clover: Many images have zero clover → use zero-inflated Dirichlet:
- Bernoulli: z_c = P(clover > 0)
- If z_c=0: Dirichlet over (green, dead) only
- If z_c=1: Dirichlet over (green, dead, clover)
"""

import modal
import os
import json
import gc
from pathlib import Path

# Modal configuration
app = modal.App("dinov2-v29-dirichlet")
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
    # Dirichlet hyperparameters
    "alpha_min": 0.1,  # Minimum concentration
    "clover_threshold": 0.5,  # Threshold for "has clover" label
}


@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={"/data": vol},
    timeout=14400,  # 4 hours
)
def train_dirichlet_model():
    """Train the Dirichlet composition model."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import timm
    import cv2
    import numpy as np
    import pandas as pd
    from torch.utils.data import Dataset, DataLoader
    from sklearn.model_selection import KFold
    from sklearn.metrics import r2_score
    from tqdm import tqdm

    print("=" * 60)
    print("V29: Dirichlet Composition + LogNormal Total")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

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

    # Dataset class
    class BiomassDataset(Dataset):
        def __init__(self, df, img_size=518, augment=False):
            self.df = df.reset_index(drop=True)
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
                # Return zeros as fallback
                img = np.zeros((self.img_size, self.img_size, 3), dtype=np.float32)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Augmentation
            if self.augment:
                if np.random.rand() > 0.5:
                    img = cv2.flip(img, 1)  # Horizontal flip

            # Resize and normalize
            img = cv2.resize(img, (self.img_size, self.img_size))
            img = img.astype(np.float32) / 255.0
            img = (img - self.mean) / self.std
            img = img.transpose(2, 0, 1)  # HWC -> CHW

            # Targets
            green = row["Dry_Green_g"]
            dead = row["Dry_Dead_g"]
            clover = row["Dry_Clover_g"]
            total = row["Dry_Total_g"]
            gdm = row["GDM_g"]

            # Compute proportions (add small epsilon for stability)
            eps = 1e-6
            component_sum = green + dead + clover + eps
            props = np.array([
                green / component_sum,
                dead / component_sum,
                clover / component_sum,
            ], dtype=np.float32)

            # Has clover flag (for zero-inflated model)
            has_clover = float(clover > CONFIG["clover_threshold"])

            return {
                "image": torch.from_numpy(img).float(),
                "total": torch.tensor(total, dtype=torch.float32),
                "gdm": torch.tensor(gdm, dtype=torch.float32),
                "proportions": torch.from_numpy(props),
                "has_clover": torch.tensor(has_clover, dtype=torch.float32),
                "green": torch.tensor(green, dtype=torch.float32),
                "dead": torch.tensor(dead, dtype=torch.float32),
                "clover": torch.tensor(clover, dtype=torch.float32),
            }

    # Model definition
    class DirichletBiomassModel(nn.Module):
        def __init__(self, backbone_name="vit_large_patch14_dinov2.lvd142m"):
            super().__init__()

            # Frozen DINOv2 backbone
            self.backbone = timm.create_model(
                backbone_name,
                pretrained=True,
                num_classes=0,
            )
            # Freeze backbone
            for param in self.backbone.parameters():
                param.requires_grad = False

            feat_dim = 1024  # DINOv2-Large

            # Head A: Total biomass (LogNormal parameters)
            self.total_head = nn.Sequential(
                nn.Linear(feat_dim, 512),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(512, 2),  # mu, log_sigma
            )

            # Head B: Dirichlet concentrations (3 components)
            self.dirichlet_head = nn.Sequential(
                nn.Linear(feat_dim, 512),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(512, 3),  # log(alpha_g), log(alpha_d), log(alpha_c)
            )

            # Head C: Clover presence (Bernoulli for zero-inflation)
            self.clover_head = nn.Sequential(
                nn.Linear(feat_dim, 256),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(256, 1),
            )

            # GDM head (separate prediction)
            self.gdm_head = nn.Sequential(
                nn.Linear(feat_dim, 256),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(256, 1),
            )

        def forward(self, x):
            # Extract features (frozen backbone)
            with torch.no_grad():
                feat = self.backbone(x)

            # Total biomass: LogNormal parameters
            total_params = self.total_head(feat)
            mu = total_params[:, 0]
            log_sigma = total_params[:, 1]

            # Dirichlet concentrations (ensure positive)
            log_alphas = self.dirichlet_head(feat)
            alphas = F.softplus(log_alphas) + CONFIG["alpha_min"]

            # Clover presence logit
            clover_logit = self.clover_head(feat).squeeze(-1)

            # GDM prediction
            gdm = F.softplus(self.gdm_head(feat).squeeze(-1))

            return {
                "mu": mu,
                "log_sigma": log_sigma,
                "alphas": alphas,
                "clover_logit": clover_logit,
                "gdm": gdm,
            }

        def predict(self, x):
            """Get point predictions for inference."""
            out = self.forward(x)

            # Total: exp(mu) for LogNormal mean
            total = torch.exp(out["mu"] + 0.5 * torch.exp(out["log_sigma"]) ** 2)

            # Proportions: Dirichlet mean = alpha_i / sum(alpha)
            alphas = out["alphas"]
            props = alphas / alphas.sum(dim=1, keepdim=True)

            # Zero out clover if predicted as absent
            clover_prob = torch.sigmoid(out["clover_logit"])
            props[:, 2] = props[:, 2] * (clover_prob > 0.5).float()
            # Renormalize
            props = props / props.sum(dim=1, keepdim=True)

            # Components
            green = total * props[:, 0]
            dead = total * props[:, 1]
            clover = total * props[:, 2]

            return {
                "Dry_Green_g": green,
                "Dry_Dead_g": dead,
                "Dry_Clover_g": clover,
                "Dry_Total_g": total,
                "GDM_g": out["gdm"],
            }

    def dirichlet_nll(alphas, targets, eps=1e-6):
        """Negative log-likelihood of Dirichlet distribution."""
        # alphas: [B, 3] concentration parameters
        # targets: [B, 3] observed proportions

        targets = targets.clamp(eps, 1 - eps)
        targets = targets / targets.sum(dim=1, keepdim=True)  # Ensure sum to 1

        alpha_sum = alphas.sum(dim=1)

        # Log B(alpha) = sum(log Gamma(alpha_i)) - log Gamma(sum(alpha_i))
        log_B = torch.lgamma(alphas).sum(dim=1) - torch.lgamma(alpha_sum)

        # Log p(x|alpha) = -log B(alpha) + sum((alpha_i - 1) * log(x_i))
        log_prob = -log_B + ((alphas - 1) * torch.log(targets)).sum(dim=1)

        return -log_prob.mean()

    def lognormal_nll(mu, log_sigma, targets, eps=1e-6):
        """Negative log-likelihood of LogNormal distribution."""
        sigma = torch.exp(log_sigma)
        log_targets = torch.log(targets + eps)

        nll = log_sigma + 0.5 * ((log_targets - mu) / sigma) ** 2
        return nll.mean()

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

        train_dataset = BiomassDataset(train_data, CONFIG["img_size"], augment=True)
        val_dataset = BiomassDataset(val_data, CONFIG["img_size"], augment=False)

        train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=4)
        val_loader = DataLoader(val_dataset, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=4)

        # Model
        model = DirichletBiomassModel().to(device)

        # Only train the heads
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
                total = batch["total"].to(device)
                props = batch["proportions"].to(device)
                has_clover = batch["has_clover"].to(device)
                gdm = batch["gdm"].to(device)

                optimizer.zero_grad()

                out = model(images)

                # Losses
                loss_total = lognormal_nll(out["mu"], out["log_sigma"], total)
                loss_dir = dirichlet_nll(out["alphas"], props)
                loss_clover = F.binary_cross_entropy_with_logits(out["clover_logit"], has_clover)
                loss_gdm = F.mse_loss(out["gdm"], gdm)

                # Combined loss
                loss = loss_total + 0.5 * loss_dir + 0.1 * loss_clover + 0.1 * loss_gdm

                loss.backward()
                optimizer.step()

                train_losses.append(loss.item())

            scheduler.step()

            # Validation
            model.eval()
            all_preds = {k: [] for k in ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "Dry_Total_g", "GDM_g"]}
            all_targets = {k: [] for k in ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "Dry_Total_g", "GDM_g"]}

            with torch.no_grad():
                for batch in val_loader:
                    images = batch["image"].to(device)

                    preds = model.predict(images)

                    for key in all_preds.keys():
                        all_preds[key].extend(preds[key].cpu().numpy().tolist())

                    all_targets["Dry_Green_g"].extend(batch["green"].numpy().tolist())
                    all_targets["Dry_Dead_g"].extend(batch["dead"].numpy().tolist())
                    all_targets["Dry_Clover_g"].extend(batch["clover"].numpy().tolist())
                    all_targets["Dry_Total_g"].extend(batch["total"].numpy().tolist())
                    all_targets["GDM_g"].extend(batch["gdm"].numpy().tolist())

            # Compute R² for each target
            r2_scores = {}
            for key in all_preds.keys():
                r2 = r2_score(all_targets[key], all_preds[key])
                r2_scores[key] = r2

            mean_r2 = np.mean(list(r2_scores.values()))
            mean_loss = np.mean(train_losses)

            print(f"Epoch {epoch+1}: Loss={mean_loss:.4f}, Val R²={mean_r2:.4f}")
            print(f"  Details: {r2_scores}")

            if mean_r2 > best_r2:
                best_r2 = mean_r2
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                print(f"  -> New best R²: {best_r2:.4f}")

        # Save best model for this fold
        save_path = DATA_DIR / f"dirichlet_v29_fold{fold}.pth"
        torch.save(best_model_state, save_path)
        vol.commit()
        print(f"Saved fold {fold} model with R²={best_r2:.4f}")

        all_results.append({
            "fold": fold,
            "best_r2": best_r2,
        })

        # Cleanup
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Summary
    mean_cv = np.mean([r["best_r2"] for r in all_results])
    print(f"\n{'='*60}")
    print(f"FINAL CV R²: {mean_cv:.4f}")
    print(f"{'='*60}")

    for r in all_results:
        print(f"  Fold {r['fold']}: {r['best_r2']:.4f}")

    # Save results
    results_file = DATA_DIR / "dirichlet_v29_results.json"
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
    """Run Dirichlet composition model training."""
    print("V29: Dirichlet Composition + LogNormal Total")
    print("=" * 60)

    mean_cv, results = train_dirichlet_model.remote()

    print("\n" + "=" * 60)
    print(f"Training complete! Mean CV R²: {mean_cv:.4f}")
    print("=" * 60)
