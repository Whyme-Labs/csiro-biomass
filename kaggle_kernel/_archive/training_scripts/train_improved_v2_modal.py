"""
Improved Biomass Training V2
============================
Key improvements based on top notebook analysis:
1. Higher resolution (518 for DINOv2, 1000 for CNN)
2. Predict only 3 targets (Total, GDM, Green), derive Clover and Dead
3. DINOv2 Giant + Lasso regression
4. Proper weighted R² validation matching competition metric
"""
import modal

app = modal.App("train-improved-biomass-v2")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch", "torchvision", "timm", "transformers",
        "opencv-python-headless", "pandas", "numpy", "tqdm",
        "scikit-learn", "albumentations", "Pillow"
    )
)
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)


@app.function(image=image, gpu="A100", timeout=21600, volumes={"/data": vol})  # 6 hours
def train_all_experiments():
    import torch
    import torch.nn as nn
    import timm
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from tqdm import tqdm
    from sklearn.model_selection import KFold
    from sklearn.linear_model import Lasso, Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel
    import albumentations as A
    import pickle
    import gc

    DATA_DIR = Path("/data")
    DEVICE = "cuda"

    results = {}

    # Load training data
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    print(f"Loaded {len(train_df)} training samples")

    # Pivot to wide format (one row per image)
    pivot_df = train_df.pivot_table(
        index=["image_path"],
        columns="target_name",
        values="target"
    ).reset_index()

    unique_images = pivot_df["image_path"].tolist()
    print(f"Unique images: {len(unique_images)}")

    # Competition weighted R² calculation
    def weighted_r2_score(y_true, y_pred, verbose=False):
        """Calculate weighted R² matching competition metric."""
        # y_true and y_pred are arrays with columns: [Green, Dead, Clover, GDM, Total]
        # Weights: Green=0.1, Dead=0.1, Clover=0.1, GDM=0.2, Total=0.5

        # Apply log transform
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

    # ============================================================
    # EXPERIMENT 1: DINOv2 Giant + Lasso (Predict 3, Derive 2)
    # ============================================================
    # SKIPPED - Already completed, Lasso failed to converge
    # Results: CV = -0.1159 ± 0.2559 (negative R², not useful)
    print("\n" + "="*70)
    print("EXPERIMENT 1: DINOv2 Giant + Lasso - SKIPPED (already completed)")
    print("Previous result: CV = -0.1159 ± 0.2559 (Lasso failed to converge)")
    print("="*70)
    results["dinov2_giant_lasso"] = {"cv_mean": -0.1159, "cv_std": 0.2559, "status": "skipped"}

    # ============================================================
    # EXPERIMENT 2: High Resolution ConvNeXt (1000px)
    # ============================================================
    print("\n" + "="*70)
    print("EXPERIMENT 2: High Resolution ConvNeXt-Base (1000px)")
    print("="*70)

    try:
        IMAGE_SIZE = 1000

        # ConvNeXt-Base model
        print("\nLoading ConvNeXt-Base...")

        class BiomassModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = timm.create_model("convnext_base.fb_in22k_ft_in1k", pretrained=True, num_classes=0)
                feat_dim = self.backbone.num_features

                # Only 3 output heads (Total, GDM, Green)
                self.head = nn.Sequential(
                    nn.Dropout(0.3),
                    nn.Linear(feat_dim, 256),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(256, 3)  # Total, GDM, Green
                )

            def forward(self, x):
                features = self.backbone(x)
                return self.head(features)

        # Augmentations
        train_transform = A.Compose([
            A.Resize(IMAGE_SIZE, IMAGE_SIZE),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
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

        # 5-fold CV
        kfold = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = []

        # Only train 3 targets
        y_targets = np.column_stack([
            pivot_df["Dry_Total_g"].values,
            pivot_df["GDM_g"].values,
            pivot_df["Dry_Green_g"].values
        ])

        y_full = np.column_stack([
            pivot_df["Dry_Green_g"].values,
            pivot_df["Dry_Dead_g"].values,
            pivot_df["Dry_Clover_g"].values,
            pivot_df["GDM_g"].values,
            pivot_df["Dry_Total_g"].values
        ])

        for fold, (train_idx, val_idx) in enumerate(kfold.split(unique_images)):
            print(f"\nFold {fold+1}/5")

            model = BiomassModel().to(DEVICE)
            optimizer = torch.optim.AdamW([
                {"params": model.backbone.parameters(), "lr": 1e-5},
                {"params": model.head.parameters(), "lr": 1e-3}
            ], weight_decay=0.01)

            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
            criterion = nn.HuberLoss()

            best_val_r2 = -float("inf")
            best_model_state = None
            patience = 10
            patience_counter = 0

            for epoch in range(50):
                # Training
                model.train()
                train_loss = 0
                np.random.shuffle(train_idx)

                for i in range(0, len(train_idx), 8):  # batch size 8 for 1000px
                    batch_idx = train_idx[i:i+8]

                    images = torch.stack([
                        load_image(unique_images[j], train_transform)
                        for j in batch_idx
                    ]).to(DEVICE)

                    targets = torch.tensor(y_targets[batch_idx], dtype=torch.float32).to(DEVICE)

                    optimizer.zero_grad()
                    outputs = model(images)
                    loss = criterion(outputs, targets)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                    train_loss += loss.item()

                scheduler.step()

                # Validation
                model.eval()
                val_preds = []

                with torch.no_grad():
                    for i in range(0, len(val_idx), 8):
                        batch_idx = val_idx[i:i+8]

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

                val_r2, _ = weighted_r2_score(y_val, y_pred_full, verbose=(epoch % 10 == 0))

                if epoch % 10 == 0:
                    print(f"  Epoch {epoch+1}: train_loss={train_loss/len(train_idx)*8:.4f}, val_R²={val_r2:.4f}")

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
            print(f"  Fold {fold+1} Best Weighted R²: {best_val_r2:.4f}")

            # Save the best model for this fold
            save_path = DATA_DIR / f"convnext_1000px_fold{fold}.pth"
            torch.save(best_model_state, save_path)
            print(f"  Saved model to {save_path}")

            del model, best_model_state
            gc.collect()
            torch.cuda.empty_cache()

        exp2_score = np.mean(cv_scores)
        exp2_std = np.std(cv_scores)
        print(f"\nConvNeXt-Base 1000px CV: {exp2_score:.4f} ± {exp2_std:.4f}")
        print(f"\nSaved 5 fold models to /data/convnext_1000px_fold*.pth")
        results["convnext_1000px"] = {"cv_mean": exp2_score, "cv_std": exp2_std}

        # Commit volume to persist saved models
        vol.commit()

    except Exception as e:
        print(f"Experiment 2 failed: {e}")
        import traceback
        traceback.print_exc()
        results["convnext_1000px"] = {"error": str(e)}

    # ============================================================
    # EXPERIMENT 3: DINOv2 Base 518px + Ridge (Baseline comparison)
    # ============================================================
    print("\n" + "="*70)
    print("EXPERIMENT 3: DINOv2 Base 518px + Ridge (Higher res baseline)")
    print("="*70)

    try:
        print("\nLoading DINOv2-Base at 518px...")
        dino_model = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0)
        dino_model = dino_model.to(DEVICE)
        dino_model.eval()

        for param in dino_model.parameters():
            param.requires_grad = False

        IMAGE_SIZE = 518

        def extract_features_518(img_path):
            img = cv2.imread(str(DATA_DIR / img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
            img = img.astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img = (img - mean) / std
            img = np.transpose(img, (2, 0, 1)).astype(np.float32)
            img_tensor = torch.tensor(img).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                features = dino_model(img_tensor).cpu().numpy()[0]
            return features

        print("Extracting features...")
        all_features = []
        for img_path in tqdm(unique_images, desc="Feature extraction"):
            features = extract_features_518(img_path)
            all_features.append(features)

        X = np.array(all_features)

        y_total = pivot_df["Dry_Total_g"].values
        y_gdm = pivot_df["GDM_g"].values
        y_green = pivot_df["Dry_Green_g"].values

        y_full = np.column_stack([
            pivot_df["Dry_Green_g"].values,
            pivot_df["Dry_Dead_g"].values,
            pivot_df["Dry_Clover_g"].values,
            pivot_df["GDM_g"].values,
            pivot_df["Dry_Total_g"].values
        ])

        kfold = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = []

        for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
            X_train, X_val = X[train_idx], X[val_idx]

            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)

            model_total = Ridge(alpha=1.0)
            model_gdm = Ridge(alpha=1.0)
            model_green = Ridge(alpha=1.0)

            model_total.fit(X_train_scaled, y_total[train_idx])
            model_gdm.fit(X_train_scaled, y_gdm[train_idx])
            model_green.fit(X_train_scaled, y_green[train_idx])

            pred_total = np.clip(model_total.predict(X_val_scaled), 0, None)
            pred_gdm = np.clip(model_gdm.predict(X_val_scaled), 0, None)
            pred_green = np.clip(model_green.predict(X_val_scaled), 0, None)
            pred_clover = np.clip(pred_gdm - pred_green, 0, None)
            pred_dead = np.clip(pred_total - pred_gdm, 0, None)

            y_pred = np.column_stack([pred_green, pred_dead, pred_clover, pred_gdm, pred_total])
            y_val = y_full[val_idx]

            fold_r2, individual_r2 = weighted_r2_score(y_val, y_pred, verbose=True)
            cv_scores.append(fold_r2)
            print(f"  Fold {fold+1} Weighted R²: {fold_r2:.4f}")

        exp3_score = np.mean(cv_scores)
        exp3_std = np.std(cv_scores)
        print(f"\nDINOv2-Base 518px + Ridge CV: {exp3_score:.4f} ± {exp3_std:.4f}")
        results["dinov2_base_518_ridge"] = {"cv_mean": exp3_score, "cv_std": exp3_std}

        del dino_model
        gc.collect()
        torch.cuda.empty_cache()

    except Exception as e:
        print(f"Experiment 3 failed: {e}")
        results["dinov2_base_518_ridge"] = {"error": str(e)}

    # ============================================================
    # SUMMARY
    # ============================================================
    print("\n" + "="*70)
    print("EXPERIMENT SUMMARY")
    print("="*70)

    for name, result in results.items():
        if "error" in result:
            print(f"{name}: FAILED - {result['error']}")
        else:
            print(f"{name}: CV Weighted R² = {result['cv_mean']:.4f} ± {result['cv_std']:.4f}")

    # Save results
    with open(DATA_DIR / "experiment_results_v2.pkl", "wb") as f:
        pickle.dump(results, f)

    vol.commit()

    return results


if __name__ == "__main__":
    with app.run():
        result = train_all_experiments.remote()
        print(f"\nFinal Results: {result}")
