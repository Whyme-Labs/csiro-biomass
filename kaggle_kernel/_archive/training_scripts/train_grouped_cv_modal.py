"""
Biomass Training with GroupKFold by State
==========================================
Fixed version that uses state-grouped cross-validation to prevent data leakage.
This gives realistic CV estimates that match LB performance.
"""
import modal

app = modal.App("train-biomass-grouped-cv")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch", "torchvision", "timm",
        "opencv-python-headless", "pandas", "numpy", "tqdm",
        "scikit-learn", "albumentations"
    )
)
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)


@app.function(image=image, gpu="A100", timeout=21600, volumes={"/data": vol})
def train_grouped_cv():
    import torch
    import torch.nn as nn
    import timm
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from tqdm import tqdm
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import r2_score
    import albumentations as A
    import gc

    DATA_DIR = Path("/data")
    DEVICE = "cuda"
    IMAGE_SIZE = 1000

    # Load training data
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    print(f"Loaded {len(train_df)} training samples")

    # Pivot to wide format
    pivot_df = train_df.pivot_table(
        index=["image_path"], columns="target_name", values="target"
    ).reset_index()

    # Get metadata for grouping
    images_df = train_df.drop_duplicates('image_path')[['image_path', 'State', 'Species']].reset_index(drop=True)
    merged_df = pd.merge(images_df, pivot_df, on='image_path')

    unique_images = merged_df["image_path"].tolist()
    groups = merged_df["State"].values
    print(f"Unique images: {len(unique_images)}")
    print(f"States: {np.unique(groups)}")

    # Competition weighted R² calculation
    def weighted_r2_score(y_true, y_pred, verbose=False):
        y_true_log = np.log1p(y_true)
        y_pred_log = np.log1p(np.clip(y_pred, 0, None))

        target_names = ["Green", "Dead", "Clover", "GDM", "Total"]
        weights = [0.1, 0.1, 0.1, 0.2, 0.5]

        individual_r2 = []
        weighted_r2 = 0
        for i, (name, w) in enumerate(zip(target_names, weights)):
            r2 = r2_score(y_true_log[:, i], y_pred_log[:, i])
            individual_r2.append(r2)
            weighted_r2 += w * r2

        if verbose:
            print(f"    Log-space R² scores:")
            for name, r2, w in zip(target_names, individual_r2, weights):
                print(f"      {name}: {r2:.4f} (weight={w})")
            print(f"    Weighted R²: {weighted_r2:.4f}")

        return weighted_r2, individual_r2

    # Model with MORE regularization
    class BiomassModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = timm.create_model("convnext_base.fb_in22k_ft_in1k", pretrained=True, num_classes=0)
            feat_dim = self.backbone.num_features

            # Higher dropout for regularization
            self.head = nn.Sequential(
                nn.Dropout(0.5),  # Increased from 0.3
                nn.Linear(feat_dim, 128),  # Reduced from 256
                nn.ReLU(),
                nn.Dropout(0.3),  # Increased from 0.2
                nn.Linear(128, 3)
            )

        def forward(self, x):
            features = self.backbone(x)
            return self.head(features)

    # Lighter augmentations (less overfitting to training patterns)
    train_transform = A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05, p=0.5),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_transform = A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def load_image(img_path, transform):
        img = cv2.imread(str(DATA_DIR / img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        augmented = transform(image=img)
        img = augmented["image"]
        img = np.transpose(img, (2, 0, 1)).astype(np.float32)
        return torch.tensor(img)

    # GroupKFold by State (4 states = 4 folds)
    gkfold = GroupKFold(n_splits=4)
    cv_scores = []

    y_targets = np.column_stack([
        merged_df["Dry_Total_g"].values,
        merged_df["GDM_g"].values,
        merged_df["Dry_Green_g"].values
    ])

    y_full = np.column_stack([
        merged_df["Dry_Green_g"].values,
        merged_df["Dry_Dead_g"].values,
        merged_df["Dry_Clover_g"].values,
        merged_df["GDM_g"].values,
        merged_df["Dry_Total_g"].values
    ])

    all_train_indices = list(range(len(unique_images)))

    for fold, (train_idx, val_idx) in enumerate(gkfold.split(all_train_indices, groups=groups)):
        val_state = groups[val_idx[0]]
        train_states = set(groups[train_idx])
        print(f"\n{'='*60}")
        print(f"Fold {fold+1}/4: Validate on {val_state} ({len(val_idx)} images)")
        print(f"Train on: {train_states} ({len(train_idx)} images)")
        print("="*60)

        model = BiomassModel().to(DEVICE)

        # Stronger weight decay for regularization
        optimizer = torch.optim.AdamW([
            {"params": model.backbone.parameters(), "lr": 5e-6},  # Lower LR
            {"params": model.head.parameters(), "lr": 5e-4}
        ], weight_decay=0.05)  # Increased from 0.01

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
        criterion = nn.HuberLoss()

        best_val_r2 = -float("inf")
        best_model_state = None
        patience = 8  # Reduced from 10
        patience_counter = 0

        train_idx_arr = np.array(train_idx)

        for epoch in range(30):  # Reduced from 50
            model.train()
            train_loss = 0
            np.random.shuffle(train_idx_arr)

            for i in range(0, len(train_idx_arr), 4):  # Smaller batch for stability
                batch_idx = train_idx_arr[i:i+4]

                images = torch.stack([
                    load_image(unique_images[j], train_transform)
                    for j in batch_idx
                ]).to(DEVICE)

                targets = torch.tensor(y_targets[batch_idx], dtype=torch.float32).to(DEVICE)

                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)  # Lower clip
                optimizer.step()

                train_loss += loss.item()

            scheduler.step()

            # Validation
            model.eval()
            val_preds = []

            with torch.no_grad():
                for i in range(0, len(val_idx), 4):
                    batch_idx = val_idx[i:i+4]

                    images = torch.stack([
                        load_image(unique_images[j], val_transform)
                        for j in batch_idx
                    ]).to(DEVICE)

                    outputs = model(images).cpu().numpy()
                    val_preds.append(outputs)

            val_preds = np.vstack(val_preds)

            # Derive all 5 targets
            pred_total = np.clip(val_preds[:, 0], 0, None)
            pred_gdm = np.clip(val_preds[:, 1], 0, None)
            pred_green = np.clip(val_preds[:, 2], 0, None)
            pred_clover = np.clip(pred_gdm - pred_green, 0, None)
            pred_dead = np.clip(pred_total - pred_gdm, 0, None)

            y_pred_full = np.column_stack([pred_green, pred_dead, pred_clover, pred_gdm, pred_total])
            y_val = y_full[val_idx]

            val_r2, _ = weighted_r2_score(y_val, y_pred_full, verbose=(epoch % 5 == 0))

            if epoch % 5 == 0:
                print(f"  Epoch {epoch+1}: train_loss={train_loss/len(train_idx)*4:.4f}, val_R²={val_r2:.4f}")

            if val_r2 > best_val_r2:
                best_val_r2 = val_r2
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break

        cv_scores.append(best_val_r2)
        print(f"\n  Fold {fold+1} ({val_state}) Best Weighted R²: {best_val_r2:.4f}")

        # Save model
        save_path = DATA_DIR / f"convnext_grouped_fold{fold}_{val_state}.pth"
        torch.save(best_model_state, save_path)
        print(f"  Saved model to {save_path}")

        del model, best_model_state
        gc.collect()
        torch.cuda.empty_cache()

    print("\n" + "="*60)
    print("GROUPED CV RESULTS (Realistic Estimate)")
    print("="*60)
    for fold, (score, state) in enumerate(zip(cv_scores, ['Tas', 'Vic', 'NSW', 'WA'])):
        print(f"  Fold {fold+1} ({state}): {score:.4f}")

    cv_mean = np.mean(cv_scores)
    cv_std = np.std(cv_scores)
    print(f"\nGrouped CV: {cv_mean:.4f} ± {cv_std:.4f}")
    print("\nThis is a realistic estimate that should match LB!")

    vol.commit()

    return {"cv_mean": cv_mean, "cv_std": cv_std, "fold_scores": cv_scores}


if __name__ == "__main__":
    with app.run():
        result = train_grouped_cv.remote()
        print(f"\nFinal: {result}")
