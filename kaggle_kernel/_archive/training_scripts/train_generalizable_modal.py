"""
Generalizable Biomass Model
============================
Key innovations to handle species/state distribution shift:

1. CLOVER GATING: Binary detection + amount prediction
   - Forces model to learn visual clover features (trifoliate leaves)
   - Prevents "always predict average clover" shortcut

2. HIERARCHICAL TARGETS: Total → Dead → GDM → Green/Clover
   - Total is most generalizable (just count plant coverage)
   - Dead is visually distinct (brown/yellow)
   - Green/Clover split only when clover detected

3. GROUPED CV FOR MODEL SELECTION:
   - Use GroupKFold by state for early stopping
   - Select models that actually generalize

4. DOMAIN-AWARE REGULARIZATION:
   - Dropout and weight decay to prevent state-specific memorization
"""
import modal

app = modal.App("train-generalizable-biomass")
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
def train_generalizable():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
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
    IMAGE_SIZE = 384  # Lower resolution for better generalization

    # Load training data
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    print(f"Loaded {len(train_df)} training samples")

    pivot_df = train_df.pivot_table(
        index=["image_path"], columns="target_name", values="target"
    ).reset_index()

    images_df = train_df.drop_duplicates('image_path')[['image_path', 'State', 'Species']].reset_index(drop=True)
    merged_df = pd.merge(images_df, pivot_df, on='image_path')

    unique_images = merged_df["image_path"].tolist()
    groups = merged_df["State"].values
    print(f"Unique images: {len(unique_images)}")
    print(f"States: {np.unique(groups)}")

    # Prepare targets
    y_total = merged_df["Dry_Total_g"].values
    y_dead = merged_df["Dry_Dead_g"].values
    y_clover = merged_df["Dry_Clover_g"].values
    y_clover_present = (y_clover > 0.5).astype(np.float32)  # Binary: clover present?

    # Full targets for evaluation
    y_full = np.column_stack([
        merged_df["Dry_Green_g"].values,
        merged_df["Dry_Dead_g"].values,
        merged_df["Dry_Clover_g"].values,
        merged_df["GDM_g"].values,
        merged_df["Dry_Total_g"].values
    ])

    print(f"\nClover presence: {y_clover_present.sum()}/{len(y_clover_present)} = {100*y_clover_present.mean():.1f}%")

    def weighted_r2_score(y_true, y_pred, verbose=False):
        """Competition weighted R² in log space"""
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
            print(f"    Per-target R² (log-space):")
            for name, r2, w in zip(target_names, individual_r2, weights):
                print(f"      {name}: {r2:.4f} (weight={w})")
            print(f"    Weighted R²: {weighted_r2:.4f}")

        return weighted_r2, individual_r2

    class GeneralizableModel(nn.Module):
        """
        Key innovation: Gated clover prediction
        - Predicts P(clover present) first
        - Only predicts clover amount if presence detected
        - Prevents "always predict average" shortcut
        """
        def __init__(self):
            super().__init__()
            # 6-channel input: RGB + vegetation indices
            self.backbone = timm.create_model("convnext_base.fb_in22k_ft_in1k", pretrained=True, num_classes=0)

            # Modify first conv for 6 channels
            old_conv = self.backbone.stem[0]
            new_conv = nn.Conv2d(6, old_conv.out_channels, old_conv.kernel_size,
                                old_conv.stride, old_conv.padding)
            with torch.no_grad():
                new_conv.weight[:, :3] = old_conv.weight
                new_conv.weight[:, 3:] = old_conv.weight.mean(dim=1, keepdim=True).expand(-1, 3, -1, -1)
                new_conv.bias = old_conv.bias
            self.backbone.stem[0] = new_conv

            feat_dim = self.backbone.num_features

            # Head A: Total biomass (should generalize best)
            self.head_total = nn.Sequential(
                nn.Dropout(0.4),
                nn.Linear(feat_dim, 256),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(256, 1)
            )

            # Head B: Dead material (visually distinct - brown/yellow)
            self.head_dead = nn.Sequential(
                nn.Dropout(0.4),
                nn.Linear(feat_dim, 128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, 1)
            )

            # Head C: Clover detection (binary) + amount
            # GATED: final_clover = sigmoid(presence) * amount
            self.head_clover_presence = nn.Sequential(
                nn.Dropout(0.4),
                nn.Linear(feat_dim, 128),
                nn.ReLU(),
                nn.Linear(128, 1)  # Logit for presence
            )
            self.head_clover_amount = nn.Sequential(
                nn.Dropout(0.4),
                nn.Linear(feat_dim, 128),
                nn.ReLU(),
                nn.Linear(128, 1)
            )

        def forward(self, x):
            features = self.backbone(x)

            total = self.head_total(features).squeeze(-1)
            dead = self.head_dead(features).squeeze(-1)

            clover_logit = self.head_clover_presence(features).squeeze(-1)
            clover_amount = self.head_clover_amount(features).squeeze(-1)

            # GATED clover: P(present) * amount
            clover_gate = torch.sigmoid(clover_logit)
            clover = clover_gate * F.relu(clover_amount)

            return {
                'total': total,
                'dead': dead,
                'clover_logit': clover_logit,
                'clover_amount': clover_amount,
                'clover': clover,
                'clover_gate': clover_gate
            }

    def compute_veg_indices(img):
        """Compute vegetation indices: ExG, VARI, GLI"""
        img_float = img.astype(np.float32) / 255.0
        R, G, B = img_float[:,:,0], img_float[:,:,1], img_float[:,:,2]
        eps = 1e-6
        exg = np.clip((2*G - R - B + 1) / 2, 0, 1)
        vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
        gli = np.clip(((2*G - R - B) / (2*G + R + B + eps) + 1) / 2, 0, 1)
        return np.stack([R, G, B, exg, vari, gli], axis=-1)

    MEAN_6CH = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5])
    STD_6CH = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25])

    train_transform = A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05, p=0.5),
    ])

    val_transform = A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    ])

    def load_image(img_path, transform, use_augmentation=True):
        img = cv2.imread(str(DATA_DIR / img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if use_augmentation:
            augmented = transform(image=img)
            img = augmented["image"]

        # Compute vegetation indices
        img = compute_veg_indices(img)

        # Normalize
        img = (img - MEAN_6CH) / STD_6CH
        img = np.transpose(img, (2, 0, 1)).astype(np.float32)
        return torch.tensor(img)

    # GroupKFold by State
    gkfold = GroupKFold(n_splits=4)
    cv_scores = []
    all_train_indices = list(range(len(unique_images)))

    for fold, (train_idx, val_idx) in enumerate(gkfold.split(all_train_indices, groups=groups)):
        val_state = groups[val_idx[0]]
        train_states = set(groups[train_idx])
        print(f"\n{'='*60}")
        print(f"Fold {fold+1}/4: Validate on {val_state} ({len(val_idx)} images)")
        print(f"Train on: {train_states} ({len(train_idx)} images)")
        print("="*60)

        # Check clover distribution in train/val
        train_clover_pct = 100 * y_clover_present[train_idx].mean()
        val_clover_pct = 100 * y_clover_present[val_idx].mean()
        print(f"Clover presence: train={train_clover_pct:.0f}%, val={val_clover_pct:.0f}%")

        model = GeneralizableModel().to(DEVICE)

        optimizer = torch.optim.AdamW([
            {"params": model.backbone.parameters(), "lr": 5e-6},
            {"params": model.head_total.parameters(), "lr": 5e-4},
            {"params": model.head_dead.parameters(), "lr": 5e-4},
            {"params": model.head_clover_presence.parameters(), "lr": 5e-4},
            {"params": model.head_clover_amount.parameters(), "lr": 5e-4},
        ], weight_decay=0.05)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

        # Loss functions
        huber = nn.HuberLoss()
        bce = nn.BCEWithLogitsLoss()

        best_val_r2 = -float("inf")
        best_model_state = None
        patience = 10
        patience_counter = 0

        train_idx_arr = np.array(train_idx)

        for epoch in range(40):
            model.train()
            train_loss = 0
            np.random.shuffle(train_idx_arr)

            for i in range(0, len(train_idx_arr), 8):
                batch_idx = train_idx_arr[i:i+8]

                images = torch.stack([
                    load_image(unique_images[j], train_transform, use_augmentation=True)
                    for j in batch_idx
                ]).to(DEVICE)

                outputs = model(images)

                # Targets
                t_total = torch.tensor(y_total[batch_idx], dtype=torch.float32).to(DEVICE)
                t_dead = torch.tensor(y_dead[batch_idx], dtype=torch.float32).to(DEVICE)
                t_clover = torch.tensor(y_clover[batch_idx], dtype=torch.float32).to(DEVICE)
                t_clover_present = torch.tensor(y_clover_present[batch_idx], dtype=torch.float32).to(DEVICE)

                # Losses
                loss_total = huber(outputs['total'], t_total)
                loss_dead = huber(outputs['dead'], t_dead)

                # Clover: binary detection + gated amount
                loss_clover_presence = bce(outputs['clover_logit'], t_clover_present)
                loss_clover_amount = huber(outputs['clover'], t_clover)

                # Combined loss (weighted)
                loss = (
                    0.5 * loss_total +      # Most important target
                    0.2 * loss_dead +
                    0.15 * loss_clover_presence +  # Binary detection
                    0.15 * loss_clover_amount      # Amount prediction
                )

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                train_loss += loss.item()

            scheduler.step()

            # Validation
            model.eval()
            val_preds = {'total': [], 'dead': [], 'clover': [], 'clover_gate': []}

            with torch.no_grad():
                for i in range(0, len(val_idx), 8):
                    batch_idx = val_idx[i:i+8]

                    images = torch.stack([
                        load_image(unique_images[j], val_transform, use_augmentation=False)
                        for j in batch_idx
                    ]).to(DEVICE)

                    outputs = model(images)

                    val_preds['total'].append(outputs['total'].cpu().numpy())
                    val_preds['dead'].append(outputs['dead'].cpu().numpy())
                    val_preds['clover'].append(outputs['clover'].cpu().numpy())
                    val_preds['clover_gate'].append(outputs['clover_gate'].cpu().numpy())

            # Concatenate predictions
            pred_total = np.clip(np.concatenate(val_preds['total']), 0, None)
            pred_dead = np.clip(np.concatenate(val_preds['dead']), 0, None)
            pred_clover = np.clip(np.concatenate(val_preds['clover']), 0, None)
            pred_gate = np.concatenate(val_preds['clover_gate'])

            # Derive other targets
            pred_gdm = np.clip(pred_total - pred_dead, 0, None)
            pred_green = np.clip(pred_gdm - pred_clover, 0, None)

            y_pred_full = np.column_stack([pred_green, pred_dead, pred_clover, pred_gdm, pred_total])
            y_val = y_full[val_idx]

            val_r2, individual_r2 = weighted_r2_score(y_val, y_pred_full, verbose=(epoch % 5 == 0))

            if epoch % 5 == 0:
                avg_gate = pred_gate.mean()
                actual_clover_pct = 100 * (y_val[:, 2] > 0.5).mean()
                pred_clover_pct = 100 * (pred_gate > 0.5).mean()
                print(f"  Epoch {epoch+1}: train_loss={train_loss/len(train_idx)*8:.4f}, val_R²={val_r2:.4f}")
                print(f"    Clover gate: avg={avg_gate:.2f}, predicted_presence={pred_clover_pct:.0f}%, actual={actual_clover_pct:.0f}%")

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
        save_path = DATA_DIR / f"generalizable_fold{fold}_{val_state}.pth"
        torch.save(best_model_state, save_path)
        print(f"  Saved model to {save_path}")

        del model, best_model_state
        gc.collect()
        torch.cuda.empty_cache()

    print("\n" + "="*60)
    print("GENERALIZABLE MODEL CV RESULTS")
    print("="*60)
    state_names = ['Tas', 'Vic', 'NSW', 'WA']
    for fold, (score, state) in enumerate(zip(cv_scores, state_names)):
        print(f"  Fold {fold+1} ({state}): {score:.4f}")

    cv_mean = np.mean(cv_scores)
    cv_std = np.std(cv_scores)
    print(f"\nGrouped CV: {cv_mean:.4f} ± {cv_std:.4f}")

    # Also report excluding NSW (the hard case)
    cv_excl_nsw = [cv_scores[i] for i in [0, 1, 3]]  # Tas, Vic, WA
    print(f"Grouped CV (excl NSW): {np.mean(cv_excl_nsw):.4f} ± {np.std(cv_excl_nsw):.4f}")

    vol.commit()

    return {"cv_mean": cv_mean, "cv_std": cv_std, "fold_scores": cv_scores}


if __name__ == "__main__":
    with app.run():
        result = train_generalizable.remote()
        print(f"\nFinal: {result}")
