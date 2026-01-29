"""
V24: Classifier-Gated Regression
================================
The NSW Zero-Clover Fix

Problem: Regression models predict ~8g (training mean) for NSW Fescue grass
because it looks "somewhat green". In Log-Space R², predicting 8g when truth
is 0g is a massive penalty.

Solution: Don't ask the regressor to predict zeros. Use a Classifier to gate it.

Architecture:
1. Train binary classifiers: Has_Clover, Has_Dead (threshold: > 1.0g)
2. At inference: final_pred = regressor_pred * classifier_prob

Approach:
- Use lightweight EfficientNet-B0 (or frozen DINOv2) for fast training
- Train on same 3-stream crops as V17 for consistency
- Output classifier probabilities for gating
"""

import modal
import os

app = modal.App("classifier-gating-v24")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0")
    .pip_install(
        "torch==2.1.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "timm>=0.9.0", "opencv-python-headless",
        "pandas", "numpy<2", "tqdm", "scikit-learn", "albumentations"
    )
)


def compute_md5(filepath):
    import hashlib
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def save_weights_verified(state_dict, save_path, vol):
    import torch
    import shutil
    from pathlib import Path

    save_path = Path(save_path)
    temp_path = save_path.with_suffix('.pth.tmp')

    print(f"  Saving weights to {save_path}...")
    torch.save(state_dict, temp_path)
    md5_hash = compute_md5(temp_path)
    print(f"    MD5: {md5_hash}")

    try:
        loaded = torch.load(temp_path, map_location="cpu", weights_only=True)
        if len(loaded) != len(state_dict):
            raise ValueError(f"Key count mismatch")
        del loaded
        print(f"    Verification passed!")
    except Exception as e:
        print(f"    VERIFICATION FAILED: {e}")
        if temp_path.exists():
            temp_path.unlink()
        raise

    if save_path.exists():
        save_path.unlink()
    shutil.move(str(temp_path), str(save_path))

    vol.commit()
    print(f"    Volume committed")

    return md5_hash


@app.function(
    image=image,
    gpu="A100",
    timeout=7200,  # 2 hours
    volumes={DATA_DIR: vol}
)
def train_classifier_gating_v24():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from torch.cuda.amp import GradScaler, autocast
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from tqdm import tqdm
    from sklearn.model_selection import KFold
    from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, r2_score
    import albumentations as A
    import gc
    import json
    import timm
    import warnings
    warnings.filterwarnings("ignore")

    CONFIG = {
        "n_folds": 5,
        "epochs": 20,
        "batch_size": 16,  # Larger batch for classifier
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "img_size": 384,   # Smaller for efficiency
        "patience": 7,
        "threshold": 1.0,  # > 1.0g means "has" component
        "seed": 42,
        # Use EfficientNet-B0 for lightweight training
        "model_name": "efficientnet_b0.ra_in1k",
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("V24: Classifier-Gated Regression")
    print("=" * 60)
    print(f"Config: {CONFIG}")
    print(f"Device: {device}")

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])
    torch.cuda.manual_seed(CONFIG["seed"])

    # Load Data
    raw_df = pd.read_csv(data_path / "train.csv")
    img_data = []
    for img_path in raw_df["image_path"].unique():
        img_rows = raw_df[raw_df["image_path"] == img_path]
        first_row = img_rows.iloc[0]
        row_data = {"image_path": img_path, "State": first_row["State"]}
        for _, row in img_rows.iterrows():
            row_data[row["target_name"]] = row["target"]
        if all(t in row_data for t in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]):
            img_data.append(row_data)
    train_df = pd.DataFrame(img_data)

    # Create binary labels
    threshold = CONFIG["threshold"]
    train_df["has_clover"] = (train_df["Dry_Clover_g"] > threshold).astype(int)
    train_df["has_dead"] = (train_df["Dry_Dead_g"] > threshold).astype(int)

    print(f"Total training images: {len(train_df)}")
    print(f"Has Clover: {train_df['has_clover'].mean()*100:.1f}%")
    print(f"Has Dead: {train_df['has_dead'].mean()*100:.1f}%")

    # Check zero distribution by state
    print("\nZero distribution by State:")
    for state in train_df["State"].unique():
        state_df = train_df[train_df["State"] == state]
        zero_clover = (state_df["Dry_Clover_g"] <= threshold).mean() * 100
        zero_dead = (state_df["Dry_Dead_g"] <= threshold).mean() * 100
        print(f"  {state}: Zero Clover={zero_clover:.1f}%, Zero Dead={zero_dead:.1f}%")

    # ==================== CLASSIFIER MODEL ====================
    class BinaryClassifier(nn.Module):
        """Lightweight binary classifier using EfficientNet-B0."""
        def __init__(self, model_name, num_classes=2):
            super().__init__()
            self.backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
            self.embed_dim = self.backbone.num_features

            # Binary heads for Has_Clover and Has_Dead
            self.head_clover = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(self.embed_dim, 128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, 1)
            )
            self.head_dead = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(self.embed_dim, 128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, 1)
            )

        def forward(self, x):
            features = self.backbone(x)
            logit_clover = self.head_clover(features)
            logit_dead = self.head_dead(features)
            return logit_clover, logit_dead

    # ==================== DATASET ====================
    class BiomassClassifierDataset(Dataset):
        """Dataset for binary classification."""
        def __init__(self, df, data_dir, img_size=384, is_train=True):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.img_size = img_size
            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])

            if is_train:
                self.transforms = A.Compose([
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.RandomRotate90(p=0.5),
                    A.RandomBrightnessContrast(p=0.3),
                    A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.3),
                ])
            else:
                self.transforms = None

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img = cv2.cvtColor(cv2.imread(str(self.data_dir / row["image_path"])), cv2.COLOR_BGR2RGB)
            H, W = img.shape[:2]

            # Use center crop (most informative region)
            if W >= 2 * H:
                crop_size = H
                center_start = (W - crop_size) // 2
                img = img[:, center_start:center_start + crop_size, :]

            if self.transforms:
                img = self.transforms(image=img)["image"]

            img = cv2.resize(img, (self.img_size, self.img_size))
            img = (img.astype(np.float32) / 255.0 - self.mean) / self.std
            img = torch.from_numpy(img).permute(2, 0, 1).float()

            has_clover = torch.tensor(row["has_clover"], dtype=torch.float32)
            has_dead = torch.tensor(row["has_dead"], dtype=torch.float32)

            # Also return raw values for analysis
            return {
                "image": img,
                "has_clover": has_clover,
                "has_dead": has_dead,
                "clover_g": torch.tensor(row["Dry_Clover_g"], dtype=torch.float32),
                "dead_g": torch.tensor(row["Dry_Dead_g"], dtype=torch.float32),
                "green_g": torch.tensor(row["Dry_Green_g"], dtype=torch.float32),
            }

    # ==================== TRAINING ====================
    def train_epoch(model, loader, optimizer, scaler, device, pos_weight_clover, pos_weight_dead):
        model.train()
        total_loss = 0

        # Use weighted BCE for imbalanced classes
        bce_clover = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_clover]).to(device))
        bce_dead = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_dead]).to(device))

        for batch in tqdm(loader, desc="Training"):
            images = batch["image"].to(device)
            labels_clover = batch["has_clover"].to(device).unsqueeze(1)
            labels_dead = batch["has_dead"].to(device).unsqueeze(1)

            optimizer.zero_grad()

            with autocast():
                logit_clover, logit_dead = model(images)
                loss_clover = bce_clover(logit_clover, labels_clover)
                loss_dead = bce_dead(logit_dead, labels_dead)
                loss = loss_clover + loss_dead

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

        return total_loss / len(loader)

    @torch.no_grad()
    def validate(model, loader, device):
        model.eval()
        all_logits_clover, all_logits_dead = [], []
        all_labels_clover, all_labels_dead = [], []
        all_clover_g, all_dead_g, all_green_g = [], [], []

        for batch in tqdm(loader, desc="Validating"):
            images = batch["image"].to(device)

            with autocast():
                logit_clover, logit_dead = model(images)

            all_logits_clover.append(logit_clover.cpu().numpy())
            all_logits_dead.append(logit_dead.cpu().numpy())
            all_labels_clover.append(batch["has_clover"].numpy())
            all_labels_dead.append(batch["has_dead"].numpy())
            all_clover_g.append(batch["clover_g"].numpy())
            all_dead_g.append(batch["dead_g"].numpy())
            all_green_g.append(batch["green_g"].numpy())

        logits_clover = np.vstack(all_logits_clover).flatten()
        logits_dead = np.vstack(all_logits_dead).flatten()
        labels_clover = np.concatenate(all_labels_clover)
        labels_dead = np.concatenate(all_labels_dead)
        clover_g = np.concatenate(all_clover_g)
        dead_g = np.concatenate(all_dead_g)
        green_g = np.concatenate(all_green_g)

        # Convert to probabilities
        prob_clover = 1 / (1 + np.exp(-logits_clover))
        prob_dead = 1 / (1 + np.exp(-logits_dead))

        # Classification metrics
        try:
            auc_clover = roc_auc_score(labels_clover, prob_clover)
        except:
            auc_clover = 0.5
        try:
            auc_dead = roc_auc_score(labels_dead, prob_dead)
        except:
            auc_dead = 0.5

        acc_clover = accuracy_score(labels_clover, (prob_clover > 0.5).astype(int))
        acc_dead = accuracy_score(labels_dead, (prob_dead > 0.5).astype(int))

        return {
            "auc_clover": auc_clover,
            "auc_dead": auc_dead,
            "acc_clover": acc_clover,
            "acc_dead": acc_dead,
            "prob_clover": prob_clover,
            "prob_dead": prob_dead,
            "labels_clover": labels_clover,
            "labels_dead": labels_dead,
            "clover_g": clover_g,
            "dead_g": dead_g,
            "green_g": green_g,
        }

    # ==================== MAIN TRAINING LOOP ====================
    kfold = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])
    fold_results = []
    all_oof_probs_clover = np.zeros(len(train_df))
    all_oof_probs_dead = np.zeros(len(train_df))

    # Compute class weights for imbalanced data
    pos_weight_clover = (1 - train_df["has_clover"].mean()) / train_df["has_clover"].mean()
    pos_weight_dead = (1 - train_df["has_dead"].mean()) / train_df["has_dead"].mean()
    print(f"\nClass weights: Clover={pos_weight_clover:.2f}, Dead={pos_weight_dead:.2f}")

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        print(f"\n{'=' * 60}")
        print(f"FOLD {fold}")
        print(f"{'=' * 60}")

        train_fold = train_df.iloc[train_idx]
        val_fold = train_df.iloc[val_idx]

        train_loader = DataLoader(
            BiomassClassifierDataset(train_fold, data_path, CONFIG["img_size"], True),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True
        )
        val_loader = DataLoader(
            BiomassClassifierDataset(val_fold, data_path, CONFIG["img_size"], False),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True
        )

        model = BinaryClassifier(CONFIG["model_name"]).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, CONFIG["epochs"], eta_min=1e-7)
        scaler = GradScaler()

        best_auc, best_state, patience_counter = 0, None, 0

        for epoch in range(CONFIG["epochs"]):
            train_loss = train_epoch(model, train_loader, optimizer, scaler, device,
                                     pos_weight_clover, pos_weight_dead)
            val_results = validate(model, val_loader, device)
            scheduler.step()

            avg_auc = (val_results["auc_clover"] + val_results["auc_dead"]) / 2
            print(f"Epoch {epoch+1}: Loss={train_loss:.4f}, "
                  f"AUC_Clover={val_results['auc_clover']:.4f}, AUC_Dead={val_results['auc_dead']:.4f}, "
                  f"Acc_Clover={val_results['acc_clover']:.4f}, Acc_Dead={val_results['acc_dead']:.4f}")

            if avg_auc > best_auc:
                best_auc = avg_auc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_val_results = val_results
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= CONFIG["patience"]:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        # Store OOF predictions
        all_oof_probs_clover[val_idx] = best_val_results["prob_clover"]
        all_oof_probs_dead[val_idx] = best_val_results["prob_dead"]

        if best_state:
            save_path = data_path / f"classifier_v24_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                fold_results.append({
                    "fold": fold,
                    "auc_clover": float(best_val_results["auc_clover"]),
                    "auc_dead": float(best_val_results["auc_dead"]),
                    "acc_clover": float(best_val_results["acc_clover"]),
                    "acc_dead": float(best_val_results["acc_dead"]),
                    "md5": md5_hash
                })
                print(f"Fold {fold}: AUC_Clover={best_val_results['auc_clover']:.4f}, "
                      f"AUC_Dead={best_val_results['auc_dead']:.4f}")
            except Exception as e:
                print(f"Save FAILED: {e}")

        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

    # ==================== GATING SIMULATION ====================
    print("\n" + "=" * 60)
    print("GATING SIMULATION (Simulating V17 + Classifier)")
    print("=" * 60)

    # Load true values
    true_clover = train_df["Dry_Clover_g"].values
    true_dead = train_df["Dry_Dead_g"].values
    true_green = train_df["Dry_Green_g"].values

    # Simulate V17 predictions as training mean (worst case for zeros)
    # In reality, we'd use actual V17 OOF predictions
    mean_clover = true_clover.mean()
    mean_dead = true_dead.mean()

    # Hard gating: pred = 0 if prob < 0.5
    gated_clover_hard = np.where(all_oof_probs_clover > 0.5, mean_clover, 0)
    gated_dead_hard = np.where(all_oof_probs_dead > 0.5, mean_dead, 0)

    # Soft gating: pred = pred * prob
    gated_clover_soft = mean_clover * all_oof_probs_clover
    gated_dead_soft = mean_dead * all_oof_probs_dead

    # Calculate R² for different gating strategies (in log space)
    def log_r2(y_true, y_pred):
        return r2_score(np.log1p(y_true), np.log1p(np.clip(y_pred, 0, None)))

    print("\nClover R² (Simulated with mean prediction):")
    print(f"  No gating (always predict mean):   {log_r2(true_clover, np.full_like(true_clover, mean_clover)):.4f}")
    print(f"  Hard gating (prob > 0.5):          {log_r2(true_clover, gated_clover_hard):.4f}")
    print(f"  Soft gating (pred * prob):         {log_r2(true_clover, gated_clover_soft):.4f}")

    print("\nDead R² (Simulated with mean prediction):")
    print(f"  No gating (always predict mean):   {log_r2(true_dead, np.full_like(true_dead, mean_dead)):.4f}")
    print(f"  Hard gating (prob > 0.5):          {log_r2(true_dead, gated_dead_hard):.4f}")
    print(f"  Soft gating (pred * prob):         {log_r2(true_dead, gated_dead_soft):.4f}")

    # Save OOF probabilities for later use with V17
    oof_data = {
        "image_paths": train_df["image_path"].tolist(),
        "prob_clover": all_oof_probs_clover.tolist(),
        "prob_dead": all_oof_probs_dead.tolist(),
        "true_clover": true_clover.tolist(),
        "true_dead": true_dead.tolist(),
        "true_green": true_green.tolist(),
    }
    oof_path = data_path / "classifier_v24_oof_probs.json"
    with open(oof_path, "w") as f:
        json.dump(oof_data, f)
    vol.commit()

    # Summary
    mean_auc_clover = np.mean([r["auc_clover"] for r in fold_results])
    mean_auc_dead = np.mean([r["auc_dead"] for r in fold_results])
    mean_acc_clover = np.mean([r["acc_clover"] for r in fold_results])
    mean_acc_dead = np.mean([r["acc_dead"] for r in fold_results])

    results = {
        "model": "classifier_v24",
        "mean_auc_clover": float(mean_auc_clover),
        "mean_auc_dead": float(mean_auc_dead),
        "mean_acc_clover": float(mean_acc_clover),
        "mean_acc_dead": float(mean_acc_dead),
        "fold_results": fold_results,
        "config": CONFIG,
    }

    results_path = data_path / "classifier_v24_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    vol.commit()

    print("\n" + "=" * 60)
    print("V24 CLASSIFIER TRAINING COMPLETE")
    print("=" * 60)
    print(f"Mean AUC Clover: {mean_auc_clover:.4f}")
    print(f"Mean AUC Dead: {mean_auc_dead:.4f}")
    print(f"Mean Acc Clover: {mean_acc_clover:.4f}")
    print(f"Mean Acc Dead: {mean_acc_dead:.4f}")

    return results


@app.local_entrypoint()
def main():
    result = train_classifier_gating_v24.remote()
    print(f"\nResults: {result}")
