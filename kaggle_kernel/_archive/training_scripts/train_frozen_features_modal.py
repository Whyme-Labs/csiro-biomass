"""
Frozen Feature Extractor + Simple Regressor
============================================
Key idea: Don't fine-tune CNN backbone at all.
1. Use frozen DINOv2 to extract features
2. Train simple Ridge/XGBoost regressor
3. This prevents overfitting to small dataset
"""
import modal
app = modal.App("train-frozen-features-biomass")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "torchvision", "timm", "opencv-python-headless", "pandas", "numpy", "tqdm", "scikit-learn", "xgboost")
)
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)

@app.function(image=image, gpu="A100", timeout=3600, volumes={"/data": vol})
def train():
    import torch
    import torch.nn as nn
    import timm
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from tqdm import tqdm
    from sklearn.model_selection import KFold
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score
    import xgboost as xgb
    import pickle

    DATA_DIR = Path("/data")
    DEVICE = "cuda"
    IMAGE_SIZE = 518  # DINOv2 native size

    print("="*60)
    print("FROZEN FEATURE EXTRACTOR + SIMPLE REGRESSOR")
    print("="*60)

    # Load DINOv2 as frozen feature extractor
    print("\nLoading DINOv2-Base as frozen feature extractor...")
    backbone = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0)
    backbone = backbone.to(DEVICE)
    backbone.eval()

    # Freeze all parameters
    for param in backbone.parameters():
        param.requires_grad = False

    feat_dim = 768  # DINOv2-Base feature dimension
    print(f"Feature dimension: {feat_dim}")

    # Simple preprocessing (no augmentation for feature extraction)
    def process_image(img_path):
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
        img = img.astype(np.float32) / 255.0
        # ImageNet normalization
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = (img - mean) / std
        img = np.transpose(img, (2, 0, 1)).astype(np.float32)
        return torch.tensor(img)

    # Load training data
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    print(f"\nLoaded {len(train_df)} training samples from {train_df['image_path'].nunique()} images")

    # Get unique images and targets
    image_data = {}
    for _, row in train_df.iterrows():
        img_path = row["image_path"]
        if img_path not in image_data:
            image_data[img_path] = {}
        image_data[img_path][row["target_name"]] = row["target"]

    unique_images = list(image_data.keys())
    print(f"Unique images: {len(unique_images)}")

    # Extract features for all training images
    print("\nExtracting features from all training images...")
    all_features = []
    all_targets = []

    with torch.no_grad():
        for img_path in tqdm(unique_images, desc="Feature extraction"):
            full_path = DATA_DIR / img_path
            img_tensor = process_image(full_path).unsqueeze(0).to(DEVICE)

            # Extract features
            features = backbone(img_tensor).cpu().numpy()[0]
            all_features.append(features)

            # Get targets
            targets = image_data[img_path]
            y = np.array([
                targets.get("Dry_Green_g", 0),
                targets.get("Dry_Dead_g", 0),
                targets.get("Dry_Clover_g", 0),
            ])
            all_targets.append(y)

    X = np.array(all_features)
    y = np.array(all_targets)
    print(f"Features shape: {X.shape}")
    print(f"Targets shape: {y.shape}")

    # Also extract with horizontal flip for augmentation
    print("\nExtracting flipped features for augmentation...")
    all_features_flip = []
    with torch.no_grad():
        for img_path in tqdm(unique_images, desc="Flip feature extraction"):
            full_path = DATA_DIR / img_path
            img = cv2.imread(str(full_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
            img = np.fliplr(img).copy()
            img = img.astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img = (img - mean) / std
            img = np.transpose(img, (2, 0, 1)).astype(np.float32)
            img_tensor = torch.tensor(img).unsqueeze(0).to(DEVICE)
            features = backbone(img_tensor).cpu().numpy()[0]
            all_features_flip.append(features)

    X_flip = np.array(all_features_flip)

    # Augmented dataset
    X_aug = np.vstack([X, X_flip])
    y_aug = np.vstack([y, y])
    print(f"Augmented features shape: {X_aug.shape}")

    # 5-fold CV with Ridge Regression
    print("\n" + "="*60)
    print("5-FOLD CV WITH RIDGE REGRESSION")
    print("="*60)

    kfold = KFold(n_splits=5, shuffle=True, random_state=42)

    ridge_cv_scores = []
    target_names = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g"]

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
        print(f"\nFold {fold+1}/5")

        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        # Train Ridge for each target
        fold_r2 = []
        for i, name in enumerate(target_names):
            model = Ridge(alpha=1.0)
            model.fit(X_train_scaled, y_train[:, i])
            pred = model.predict(X_val_scaled)
            r2 = r2_score(y_val[:, i], pred)
            fold_r2.append(r2)

        # Calculate derived targets R²
        y_pred_all = np.column_stack([
            Ridge(alpha=1.0).fit(X_train_scaled, y_train[:, i]).predict(X_val_scaled)
            for i in range(3)
        ])

        # Derived targets
        pred_gdm = y_pred_all[:, 0] + y_pred_all[:, 2]
        pred_total = y_pred_all[:, 0] + y_pred_all[:, 1] + y_pred_all[:, 2]
        true_gdm = y_val[:, 0] + y_val[:, 2]
        true_total = y_val[:, 0] + y_val[:, 1] + y_val[:, 2]

        r2_gdm = r2_score(true_gdm, pred_gdm)
        r2_total = r2_score(true_total, pred_total)

        # Weighted R² (competition metric)
        weighted_r2 = (0.1 * fold_r2[0] + 0.1 * fold_r2[1] + 0.1 * fold_r2[2] +
                       0.2 * r2_gdm + 0.5 * r2_total)

        ridge_cv_scores.append(weighted_r2)
        print(f"  Green R²: {fold_r2[0]:.4f}, Dead R²: {fold_r2[1]:.4f}, Clover R²: {fold_r2[2]:.4f}")
        print(f"  GDM R²: {r2_gdm:.4f}, Total R²: {r2_total:.4f}")
        print(f"  Weighted R²: {weighted_r2:.4f}")

    print(f"\nRidge CV Mean Weighted R²: {np.mean(ridge_cv_scores):.4f} ± {np.std(ridge_cv_scores):.4f}")

    # 5-fold CV with XGBoost
    print("\n" + "="*60)
    print("5-FOLD CV WITH XGBOOST")
    print("="*60)

    xgb_cv_scores = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
        print(f"\nFold {fold+1}/5")

        # Use augmented data for training
        X_train = np.vstack([X[train_idx], X_flip[train_idx]])
        y_train = np.vstack([y[train_idx], y[train_idx]])
        X_val, y_val = X[val_idx], y[val_idx]

        # Train XGBoost for each target
        fold_preds = []
        for i, name in enumerate(target_names):
            model = xgb.XGBRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                tree_method='hist',
                device='cuda'
            )
            model.fit(X_train, y_train[:, i], eval_set=[(X_val, y_val[:, i])], verbose=False)
            pred = model.predict(X_val)
            fold_preds.append(pred)

        y_pred_all = np.column_stack(fold_preds)

        # Calculate R² for each target
        fold_r2 = [r2_score(y_val[:, i], y_pred_all[:, i]) for i in range(3)]

        # Derived targets
        pred_gdm = y_pred_all[:, 0] + y_pred_all[:, 2]
        pred_total = y_pred_all[:, 0] + y_pred_all[:, 1] + y_pred_all[:, 2]
        true_gdm = y_val[:, 0] + y_val[:, 2]
        true_total = y_val[:, 0] + y_val[:, 1] + y_val[:, 2]

        r2_gdm = r2_score(true_gdm, pred_gdm)
        r2_total = r2_score(true_total, pred_total)

        # Weighted R²
        weighted_r2 = (0.1 * fold_r2[0] + 0.1 * fold_r2[1] + 0.1 * fold_r2[2] +
                       0.2 * r2_gdm + 0.5 * r2_total)

        xgb_cv_scores.append(weighted_r2)
        print(f"  Green R²: {fold_r2[0]:.4f}, Dead R²: {fold_r2[1]:.4f}, Clover R²: {fold_r2[2]:.4f}")
        print(f"  GDM R²: {r2_gdm:.4f}, Total R²: {r2_total:.4f}")
        print(f"  Weighted R²: {weighted_r2:.4f}")

    print(f"\nXGBoost CV Mean Weighted R²: {np.mean(xgb_cv_scores):.4f} ± {np.std(xgb_cv_scores):.4f}")

    # Train final models on all data
    print("\n" + "="*60)
    print("TRAINING FINAL MODELS ON ALL DATA")
    print("="*60)

    # Use best approach based on CV
    best_approach = "xgb" if np.mean(xgb_cv_scores) > np.mean(ridge_cv_scores) else "ridge"
    print(f"Best approach: {best_approach}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_aug)

    final_models = {}
    if best_approach == "ridge":
        for i, name in enumerate(target_names):
            model = Ridge(alpha=1.0)
            model.fit(X_scaled, y_aug[:, i])
            final_models[name] = model
    else:
        for i, name in enumerate(target_names):
            model = xgb.XGBRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                tree_method='hist',
                device='cuda'
            )
            model.fit(X_aug, y_aug[:, i], verbose=False)
            final_models[name] = model

    # Save everything
    save_dict = {
        "scaler": scaler,
        "models": final_models,
        "approach": best_approach,
        "ridge_cv_mean": np.mean(ridge_cv_scores),
        "xgb_cv_mean": np.mean(xgb_cv_scores),
        "feature_dim": feat_dim,
        "image_size": IMAGE_SIZE,
    }

    with open(DATA_DIR / "frozen_features_models.pkl", "wb") as f:
        pickle.dump(save_dict, f)

    # Also save the feature arrays for potential ensemble use
    np.save(DATA_DIR / "train_features.npy", X)
    np.save(DATA_DIR / "train_targets.npy", y)
    np.save(DATA_DIR / "train_image_paths.npy", np.array(unique_images))

    vol.commit()

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Ridge CV Weighted R²: {np.mean(ridge_cv_scores):.4f} ± {np.std(ridge_cv_scores):.4f}")
    print(f"XGBoost CV Weighted R²: {np.mean(xgb_cv_scores):.4f} ± {np.std(xgb_cv_scores):.4f}")
    print(f"Best approach: {best_approach}")
    print(f"Saved to: frozen_features_models.pkl")

    return {
        "ridge_cv": np.mean(ridge_cv_scores),
        "xgb_cv": np.mean(xgb_cv_scores),
        "best": best_approach
    }

if __name__ == "__main__":
    with app.run():
        result = train.remote()
        print(f"\nResult: {result}")
