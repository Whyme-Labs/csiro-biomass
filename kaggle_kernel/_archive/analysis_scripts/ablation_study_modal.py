"""
Ablation Study: What factors matter for generalization?
========================================================
Tests:
1. RGB (3ch) vs Vegetation Indices (6ch)
2. Resolution: 384px vs 512px vs 768px
3. Random KFold vs GroupKFold by State
4. Frozen features vs Fine-tuned

Uses ConvNeXt-Base as the backbone for all experiments.
"""
import modal

app = modal.App("biomass-ablation-study")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch", "torchvision", "timm",
        "opencv-python-headless", "pandas", "numpy", "tqdm",
        "scikit-learn", "albumentations"
    )
)
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)


@app.function(image=image, gpu="A100", timeout=14400, volumes={"/data": vol})
def run_ablation():
    import torch
    import torch.nn as nn
    import timm
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from tqdm import tqdm
    from sklearn.model_selection import KFold, GroupKFold
    from sklearn.metrics import r2_score
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    import albumentations as A
    import gc

    DATA_DIR = Path("/data")
    DEVICE = "cuda"

    # Load training data
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    pivot_df = train_df.pivot_table(index="image_path", columns="target_name", values="target").reset_index()
    images_df = train_df.drop_duplicates('image_path')[['image_path', 'State', 'Species']].reset_index(drop=True)
    merged_df = pd.merge(images_df, pivot_df, on='image_path')

    unique_images = merged_df["image_path"].tolist()
    groups = merged_df["State"].values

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

    print(f"Loaded {len(unique_images)} images")

    def weighted_r2_score(y_true, y_pred):
        """Competition weighted R² in log space"""
        y_true_log = np.log1p(y_true)
        y_pred_log = np.log1p(np.clip(y_pred, 0, None))

        weights = [0.1, 0.1, 0.1, 0.2, 0.5]
        weighted_r2 = 0
        for i, w in enumerate(weights):
            r2 = r2_score(y_true_log[:, i], y_pred_log[:, i])
            weighted_r2 += w * r2
        return weighted_r2

    def compute_veg_indices(img):
        """Compute vegetation indices: ExG, VARI, GLI"""
        img_float = img.astype(np.float32) / 255.0
        R, G, B = img_float[:,:,0], img_float[:,:,1], img_float[:,:,2]
        eps = 1e-6
        exg = np.clip((2*G - R - B + 1) / 2, 0, 1)
        vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
        gli = np.clip(((2*G - R - B) / (2*G + R + B + eps) + 1) / 2, 0, 1)
        return np.stack([R, G, B, exg, vari, gli], axis=-1)

    results = {}

    # ============================================================
    # ABLATION 1: RGB (3ch) vs Vegetation Indices (6ch)
    # Using frozen ConvNeXt-Base features + Ridge regression
    # ============================================================
    print("\n" + "="*70)
    print("ABLATION 1: RGB (3ch) vs Vegetation Indices (6ch)")
    print("="*70)

    for n_channels, use_veg in [(3, False), (6, True)]:
        print(f"\n--- Testing {n_channels} channels (veg_indices={use_veg}) ---")

        # Load ConvNeXt-Base
        backbone = timm.create_model("convnext_base.fb_in22k_ft_in1k", pretrained=True, num_classes=0)

        if use_veg:
            # Modify first conv for 6 channels
            old_conv = backbone.stem[0]
            new_conv = nn.Conv2d(6, old_conv.out_channels, old_conv.kernel_size, old_conv.stride, old_conv.padding)
            # Initialize new channels with average of RGB weights
            with torch.no_grad():
                new_conv.weight[:, :3] = old_conv.weight
                new_conv.weight[:, 3:] = old_conv.weight.mean(dim=1, keepdim=True).expand(-1, 3, -1, -1)
                new_conv.bias = old_conv.bias
            backbone.stem[0] = new_conv

        backbone = backbone.to(DEVICE).eval()
        for param in backbone.parameters():
            param.requires_grad = False

        IMAGE_SIZE = 384
        MEAN_3CH = np.array([0.485, 0.456, 0.406])
        STD_3CH = np.array([0.229, 0.224, 0.225])
        MEAN_6CH = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5])
        STD_6CH = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25])

        # Extract features
        all_features = []
        for img_path in tqdm(unique_images, desc="Extracting features"):
            img = cv2.imread(str(DATA_DIR / img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

            if use_veg:
                img = compute_veg_indices(img)
                img = (img - MEAN_6CH) / STD_6CH
            else:
                img = img.astype(np.float32) / 255.0
                img = (img - MEAN_3CH) / STD_3CH

            img = np.transpose(img, (2, 0, 1)).astype(np.float32)
            img_tensor = torch.tensor(img).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                features = backbone(img_tensor).cpu().numpy()[0]
            all_features.append(features)

        X = np.array(all_features)
        print(f"Features shape: {X.shape}")

        # Test with Random KFold
        kfold = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_random = []

        for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X[train_idx])
            X_val = scaler.transform(X[val_idx])

            y_pred = np.column_stack([
                Ridge(alpha=1.0).fit(X_train, y_targets[train_idx, i]).predict(X_val)
                for i in range(3)
            ])

            # Derive all 5 targets
            pred_total = np.clip(y_pred[:, 0], 0, None)
            pred_gdm = np.clip(y_pred[:, 1], 0, None)
            pred_green = np.clip(y_pred[:, 2], 0, None)
            pred_clover = np.clip(pred_gdm - pred_green, 0, None)
            pred_dead = np.clip(pred_total - pred_gdm, 0, None)

            y_pred_full = np.column_stack([pred_green, pred_dead, pred_clover, pred_gdm, pred_total])
            score = weighted_r2_score(y_full[val_idx], y_pred_full)
            cv_random.append(score)

        # Test with GroupKFold by State
        gkfold = GroupKFold(n_splits=4)
        cv_grouped = []

        for fold, (train_idx, val_idx) in enumerate(gkfold.split(X, groups=groups)):
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X[train_idx])
            X_val = scaler.transform(X[val_idx])

            y_pred = np.column_stack([
                Ridge(alpha=1.0).fit(X_train, y_targets[train_idx, i]).predict(X_val)
                for i in range(3)
            ])

            pred_total = np.clip(y_pred[:, 0], 0, None)
            pred_gdm = np.clip(y_pred[:, 1], 0, None)
            pred_green = np.clip(y_pred[:, 2], 0, None)
            pred_clover = np.clip(pred_gdm - pred_green, 0, None)
            pred_dead = np.clip(pred_total - pred_gdm, 0, None)

            y_pred_full = np.column_stack([pred_green, pred_dead, pred_clover, pred_gdm, pred_total])
            score = weighted_r2_score(y_full[val_idx], y_pred_full)
            cv_grouped.append(score)

        key = f"{n_channels}ch"
        results[key] = {
            "random_cv": np.mean(cv_random),
            "random_std": np.std(cv_random),
            "grouped_cv": np.mean(cv_grouped),
            "grouped_std": np.std(cv_grouped),
        }

        print(f"  Random KFold: {np.mean(cv_random):.4f} ± {np.std(cv_random):.4f}")
        print(f"  GroupKFold:   {np.mean(cv_grouped):.4f} ± {np.std(cv_grouped):.4f}")
        print(f"  Gap:          {np.mean(cv_random) - np.mean(cv_grouped):.4f}")

        del backbone
        gc.collect()
        torch.cuda.empty_cache()

    # ============================================================
    # ABLATION 2: Resolution comparison (with 6ch)
    # ============================================================
    print("\n" + "="*70)
    print("ABLATION 2: Resolution comparison (384 vs 512 vs 768)")
    print("="*70)

    for IMAGE_SIZE in [384, 512, 768]:
        print(f"\n--- Testing {IMAGE_SIZE}px ---")

        backbone = timm.create_model("convnext_base.fb_in22k_ft_in1k", pretrained=True, num_classes=0)
        old_conv = backbone.stem[0]
        new_conv = nn.Conv2d(6, old_conv.out_channels, old_conv.kernel_size, old_conv.stride, old_conv.padding)
        with torch.no_grad():
            new_conv.weight[:, :3] = old_conv.weight
            new_conv.weight[:, 3:] = old_conv.weight.mean(dim=1, keepdim=True).expand(-1, 3, -1, -1)
            new_conv.bias = old_conv.bias
        backbone.stem[0] = new_conv
        backbone = backbone.to(DEVICE).eval()

        for param in backbone.parameters():
            param.requires_grad = False

        all_features = []
        for img_path in tqdm(unique_images, desc=f"Extracting {IMAGE_SIZE}px"):
            img = cv2.imread(str(DATA_DIR / img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
            img = compute_veg_indices(img)
            img = (img - MEAN_6CH) / STD_6CH
            img = np.transpose(img, (2, 0, 1)).astype(np.float32)
            img_tensor = torch.tensor(img).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                features = backbone(img_tensor).cpu().numpy()[0]
            all_features.append(features)

        X = np.array(all_features)

        # GroupKFold only (realistic estimate)
        gkfold = GroupKFold(n_splits=4)
        cv_grouped = []

        for fold, (train_idx, val_idx) in enumerate(gkfold.split(X, groups=groups)):
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X[train_idx])
            X_val = scaler.transform(X[val_idx])

            y_pred = np.column_stack([
                Ridge(alpha=1.0).fit(X_train, y_targets[train_idx, i]).predict(X_val)
                for i in range(3)
            ])

            pred_total = np.clip(y_pred[:, 0], 0, None)
            pred_gdm = np.clip(y_pred[:, 1], 0, None)
            pred_green = np.clip(y_pred[:, 2], 0, None)
            pred_clover = np.clip(pred_gdm - pred_green, 0, None)
            pred_dead = np.clip(pred_total - pred_gdm, 0, None)

            y_pred_full = np.column_stack([pred_green, pred_dead, pred_clover, pred_gdm, pred_total])
            score = weighted_r2_score(y_full[val_idx], y_pred_full)
            cv_grouped.append(score)

        results[f"{IMAGE_SIZE}px"] = {
            "grouped_cv": np.mean(cv_grouped),
            "grouped_std": np.std(cv_grouped),
        }

        print(f"  GroupKFold: {np.mean(cv_grouped):.4f} ± {np.std(cv_grouped):.4f}")

        del backbone
        gc.collect()
        torch.cuda.empty_cache()

    # ============================================================
    # SUMMARY
    # ============================================================
    print("\n" + "="*70)
    print("ABLATION STUDY SUMMARY")
    print("="*70)

    print("\n--- RGB vs Vegetation Indices ---")
    for key in ["3ch", "6ch"]:
        if key in results:
            r = results[key]
            print(f"{key}: Random={r['random_cv']:.4f}, Grouped={r['grouped_cv']:.4f}, Gap={r['random_cv']-r['grouped_cv']:.4f}")

    print("\n--- Resolution Comparison (6ch, GroupKFold) ---")
    for key in ["384px", "512px", "768px"]:
        if key in results:
            r = results[key]
            print(f"{key}: {r['grouped_cv']:.4f} ± {r['grouped_std']:.4f}")

    return results


if __name__ == "__main__":
    with app.run():
        result = run_ablation.remote()
        print(f"\nFinal Results: {result}")
