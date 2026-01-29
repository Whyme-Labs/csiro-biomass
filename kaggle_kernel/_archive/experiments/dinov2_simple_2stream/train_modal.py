"""
DINOv2 Simple 2-Stream Training on Modal
=========================================
Matches the 0.67 LB reference notebook exactly.
Train 5-fold models and save weights.
"""

import modal
import os

# Modal setup
app = modal.App("dinov2-simple-2stream")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install([
        "torch",
        "torchvision",
        "transformers",
        "pandas",
        "numpy",
        "opencv-python-headless",
        "scikit-learn",
        "albumentations",
        "tqdm",
        "huggingface_hub",
    ])
)


@app.function(
    image=image,
    gpu="A100",
    timeout=7200,
    volumes={DATA_DIR: vol},
)
def train():
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from tqdm import tqdm
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    from transformers import AutoModel
    from sklearn.model_selection import StratifiedKFold
    import gc

    # Config
    TRAIN_DIR = Path(DATA_DIR) / "train"
    TRAIN_CSV = Path(DATA_DIR) / "train.csv"
    OUTPUT_DIR = Path(DATA_DIR) / "dinov2_simple_2stream_weights"
    OUTPUT_DIR.mkdir(exist_ok=True)

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    IMG_SIZE = 448
    BATCH_SIZE = 8
    EPOCHS = 15
    LR = 1e-3
    N_FOLDS = 5
    SEED = 42

    print(f"Device: {DEVICE}")
    print(f"Training with IMG_SIZE={IMG_SIZE}, BATCH_SIZE={BATCH_SIZE}")

    # =========================================
    # Model Architecture
    # =========================================
    class DINOv2TwoStreamRegressor(nn.Module):
        def __init__(self, n_targets=3, model_name="facebook/dinov2-large",
                     freeze_backbone=True, hidden_dim=512, dropout=0.1):
            super().__init__()

            print(f"Loading DINOv2 from {model_name}...")
            self.backbone = AutoModel.from_pretrained(model_name)
            embed_dim = self.backbone.config.hidden_size

            pooled_dim = embed_dim * 3  # CLS + avg + max

            self.regressor = nn.Sequential(
                nn.Linear(pooled_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )

            if freeze_backbone:
                for p in self.backbone.parameters():
                    p.requires_grad = False

        def _pool_tokens(self, outputs):
            last_hidden = outputs.last_hidden_state
            cls = last_hidden[:, 0]
            patches = last_hidden[:, 1:]
            avg_pool = patches.mean(dim=1)
            max_pool = patches.max(dim=1)[0]
            return torch.cat([cls, avg_pool, max_pool], dim=1)

        def forward(self, x_left, x_right):
            out_l = self.backbone(pixel_values=x_left)
            out_r = self.backbone(pixel_values=x_right)
            emb_l = self._pool_tokens(out_l)
            emb_r = self._pool_tokens(out_r)
            combined = torch.cat([emb_l, emb_r], dim=1)
            return self.regressor(combined)

    # =========================================
    # Dataset
    # =========================================
    class BiomassTwoStreamDataset(Dataset):
        def __init__(self, df, data_dir, transforms=None, is_test=False):
            self.df = df.reset_index(drop=True)
            self.data_dir = data_dir
            self.transforms = transforms
            self.is_test = is_test

            if not is_test:
                self.targets = df[["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]].values.astype("float32")

        def __len__(self):
            return len(self.df)

        def split_into_two_squares(self, img):
            H, W, _ = img.shape
            if W >= H:
                left = img[:, :H, :]
                right = img[:, W-H:, :]
            else:
                left = img[:W, :, :]
                right = img[H-W:, :, :]
            return left, right

        def __getitem__(self, idx):
            img_path = self.df.iloc[idx]["image_path"]
            full_path = os.path.join(self.data_dir, img_path)

            img = cv2.imread(full_path)
            if img is None:
                raise FileNotFoundError(f"Image not found: {full_path}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            x_left, x_right = self.split_into_two_squares(img)

            if self.transforms:
                x_left = self.transforms(image=x_left)["image"]
                x_right = self.transforms(image=x_right)["image"]

            if self.is_test:
                return x_left, x_right
            else:
                y = torch.tensor(self.targets[idx], dtype=torch.float32)
                return x_left, x_right, y

    # =========================================
    # Transforms
    # =========================================
    def get_train_transforms():
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, p=0.5),
            A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05, p=0.5),
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])

    def get_val_transforms():
        return A.Compose([
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])

    # =========================================
    # Metrics
    # =========================================
    def expand_predictions(preds_3):
        P_Clover = np.clip(preds_3[:, 0], 0, None)
        P_Dead = np.clip(preds_3[:, 1], 0, None)
        P_Green = np.clip(preds_3[:, 2], 0, None)
        P_GDM = P_Green + P_Clover
        P_Total = P_GDM + P_Dead
        return np.stack([P_Clover, P_Dead, P_Green, P_Total, P_GDM], axis=1)

    def weighted_r2_score(y_true_5, y_pred_5):
        weights = np.array([0.1, 0.1, 0.1, 0.5, 0.2])
        r2_scores = []
        for i in range(5):
            y_t = y_true_5[:, i]
            y_p = y_pred_5[:, i]
            ss_res = np.sum((y_t - y_p) ** 2)
            ss_tot = np.sum((y_t - np.mean(y_t)) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
            r2_scores.append(r2)
        r2_scores = np.array(r2_scores)
        return np.sum(r2_scores * weights) / np.sum(weights), r2_scores

    # =========================================
    # Training
    # =========================================
    # Load and preprocess data
    train_df = pd.read_csv(TRAIN_CSV)
    train_df["image_id"] = train_df["image_path"].apply(lambda x: x.split('/')[-1].split('.')[0])

    train_pivot = train_df.pivot(
        index="image_id",
        columns="target_name",
        values="target"
    ).reset_index()

    meta_df = train_df.drop_duplicates(subset="image_id").drop(
        columns=["sample_id", "target_name", "target"]
    )

    train_processed_df = meta_df.merge(train_pivot, on="image_id", how="left")
    print(f"Total training images: {len(train_processed_df)}")

    # Create folds
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    train_processed_df["fold"] = -1
    for fold, (train_idx, val_idx) in enumerate(skf.split(train_processed_df, train_processed_df["State"])):
        train_processed_df.loc[val_idx, "fold"] = fold

    # Train each fold
    fold_scores = []

    for fold in range(N_FOLDS):
        print(f"\n{'='*60}")
        print(f"FOLD {fold}")
        print(f"{'='*60}")

        train_fold_df = train_processed_df[train_processed_df["fold"] != fold].reset_index(drop=True)
        val_fold_df = train_processed_df[train_processed_df["fold"] == fold].reset_index(drop=True)

        print(f"Train: {len(train_fold_df)}, Val: {len(val_fold_df)}")

        train_dataset = BiomassTwoStreamDataset(
            train_fold_df, DATA_DIR, transforms=get_train_transforms()
        )
        val_dataset = BiomassTwoStreamDataset(
            val_fold_df, DATA_DIR, transforms=get_val_transforms()
        )

        train_loader = DataLoader(
            train_dataset, batch_size=BATCH_SIZE, shuffle=True,
            num_workers=4, pin_memory=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=BATCH_SIZE * 2, shuffle=False,
            num_workers=4, pin_memory=True
        )

        # Model
        model = DINOv2TwoStreamRegressor(
            n_targets=3,
            model_name="facebook/dinov2-large",
            freeze_backbone=True,
            hidden_dim=512,
            dropout=0.1
        ).to(DEVICE)

        criterion = nn.MSELoss()
        optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=LR, weight_decay=1e-6
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

        best_score = -float('inf')
        best_model_state = None

        for epoch in range(EPOCHS):
            # Train
            model.train()
            train_loss = 0.0
            for img_left, img_right, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
                img_left = img_left.to(DEVICE)
                img_right = img_right.to(DEVICE)
                targets = targets.to(DEVICE)

                optimizer.zero_grad()
                preds = model(img_left, img_right)
                loss = criterion(preds, targets)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * img_left.size(0)

            train_loss /= len(train_loader.dataset)

            # Validate
            model.eval()
            val_preds = []
            val_targets = []
            with torch.no_grad():
                for img_left, img_right, targets in val_loader:
                    img_left = img_left.to(DEVICE)
                    img_right = img_right.to(DEVICE)
                    preds = model(img_left, img_right)
                    val_preds.append(preds.cpu().numpy())
                    val_targets.append(targets.numpy())

            val_preds = np.concatenate(val_preds, axis=0)
            val_targets = np.concatenate(val_targets, axis=0)

            # Expand to 5 targets
            val_preds_5 = expand_predictions(val_preds)
            val_targets_5 = expand_predictions(val_targets)

            score, r2_scores = weighted_r2_score(val_targets_5, val_preds_5)

            print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Val R²={score:.4f}")
            print(f"  Per-target R²: Clover={r2_scores[0]:.3f}, Dead={r2_scores[1]:.3f}, "
                  f"Green={r2_scores[2]:.3f}, Total={r2_scores[3]:.3f}, GDM={r2_scores[4]:.3f}")

            scheduler.step()

            if score > best_score:
                best_score = score
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                print(f"  -> New best score: {best_score:.4f}")

        # Save best model
        save_path = OUTPUT_DIR / f"model_fold_{fold}.pth"
        torch.save(best_model_state, save_path)
        print(f"Saved fold {fold} model to {save_path}")
        fold_scores.append(best_score)

        # Cleanup
        del model, train_loader, val_loader
        gc.collect()
        torch.cuda.empty_cache()

    # Summary
    print(f"\n{'='*60}")
    print("TRAINING COMPLETE")
    print(f"{'='*60}")
    print(f"Fold scores: {fold_scores}")
    print(f"Mean CV score: {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")

    # Commit to volume
    vol.commit()
    print(f"\nWeights saved to Modal volume: {OUTPUT_DIR}")

    return {
        "fold_scores": fold_scores,
        "mean_cv": float(np.mean(fold_scores)),
        "std_cv": float(np.std(fold_scores)),
    }


@app.local_entrypoint()
def main():
    result = train.remote()
    print(f"\nResults: {result}")
