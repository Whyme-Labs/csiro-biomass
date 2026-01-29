"""
V28: k-NN Retrieval-Augmented Regression
========================================
Strategy: With only 350 images, non-parametric retrieval often beats memorization.
For an unseen test image, find the K most similar training images and use their
targets as a weighted prediction.

This explicitly handles the "NSW Catastrophe" - if a test image looks weird but
somewhat resembles a training outlier, k-NN captures that relationship instantly.

Pipeline:
1. Extract frozen DINOv2 features for all images
2. Build k-NN index with training features + targets
3. For each test image: retrieve K neighbors, weighted average of targets
4. Hybrid option: Model(x) + λ × (kNN(x) - Model(neighbors))
"""

import modal
import os
import json
import gc
import pickle
from pathlib import Path

# Modal configuration
app = modal.App("dinov2-v28-knn-retrieval")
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
        "faiss-cpu",  # For fast k-NN search
    )
)


@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={"/data": vol},
    timeout=3600,
)
def extract_features_and_build_index():
    """Extract DINOv2 features and build k-NN index."""
    import torch
    import timm
    import cv2
    import numpy as np
    import pandas as pd
    from tqdm import tqdm
    import faiss

    print("=" * 60)
    print("V28: k-NN Retrieval-Augmented Regression")
    print("=" * 60)

    # Load DINOv2 backbone
    print("\nLoading DINOv2-Large backbone...")
    backbone = timm.create_model(
        "vit_large_patch14_dinov2.lvd142m",
        pretrained=True,
        num_classes=0,
    )
    backbone = backbone.cuda().eval()
    print("Backbone loaded")

    IMG_SIZE = 518

    # Load training data
    train_csv = DATA_DIR / "train.csv"
    if not train_csv.exists():
        train_csv = Path("/kaggle/input/csiro-biomass/train.csv")
    train_df = pd.read_csv(train_csv)

    # Pivot to get targets per image
    targets_wide = train_df.pivot(
        index="image_path", columns="target_name", values="target"
    ).reset_index()

    unique_images = targets_wide["image_path"].tolist()
    print(f"Processing {len(unique_images)} unique images")

    # ImageNet normalization
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    # Extract features
    features = []
    targets = []
    image_paths = []

    with torch.no_grad():
        for _, row in tqdm(targets_wide.iterrows(), total=len(targets_wide), desc="Extracting features"):
            img_path = row["image_path"]
            try:
                # Load and preprocess image - image_path is like "train/ID123.jpg"
                full_path = str(DATA_DIR / img_path)

                img = cv2.imread(full_path)
                if img is None:
                    print(f"WARNING: Could not load {full_path}")
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                img = img.astype(np.float32) / 255.0

                # Normalize
                img = (img - mean) / std
                img = img.transpose(2, 0, 1)  # HWC -> CHW

                # To tensor
                x = torch.from_numpy(img).float().unsqueeze(0).cuda()

                # Extract features
                feat = backbone(x)  # [1, 1024]
                features.append(feat.cpu().numpy().squeeze())

                # Store targets
                target_dict = {
                    "Dry_Clover_g": row["Dry_Clover_g"],
                    "Dry_Dead_g": row["Dry_Dead_g"],
                    "Dry_Green_g": row["Dry_Green_g"],
                    "Dry_Total_g": row["Dry_Total_g"],
                    "GDM_g": row["GDM_g"],
                }
                targets.append(target_dict)
                image_paths.append(img_path)

            except Exception as e:
                print(f"Error processing {img_path}: {e}")

    features = np.array(features).astype(np.float32)
    print(f"\nFeatures shape: {features.shape}")

    # Normalize features for cosine similarity
    faiss.normalize_L2(features)

    # Build FAISS index for fast k-NN
    print("\nBuilding FAISS index...")
    d = features.shape[1]  # 1024
    index = faiss.IndexFlatIP(d)  # Inner product = cosine similarity after L2 norm
    index.add(features)
    print(f"Index built with {index.ntotal} vectors")

    # Save everything
    data = {
        "features": features,
        "targets": targets,
        "image_paths": image_paths,
    }

    features_file = DATA_DIR / "knn_features_v28.pkl"
    with open(features_file, "wb") as f:
        pickle.dump(data, f)

    # Save FAISS index
    index_file = DATA_DIR / "knn_index_v28.faiss"
    faiss.write_index(index, str(index_file))

    vol.commit()
    print(f"\nSaved features to {features_file}")
    print(f"Saved index to {index_file}")

    return data


@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={"/data": vol},
    timeout=3600,
)
def evaluate_knn_cv():
    """Evaluate k-NN retrieval with cross-validation."""
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import KFold
    from sklearn.metrics import r2_score
    import faiss
    import pickle

    print("=" * 60)
    print("Evaluating k-NN Retrieval (Cross-Validation)")
    print("=" * 60)

    # Load features
    features_file = DATA_DIR / "knn_features_v28.pkl"
    with open(features_file, "rb") as f:
        data = pickle.load(f)

    features = data["features"]
    targets = data["targets"]
    image_paths = data["image_paths"]

    n_samples = len(features)
    print(f"Loaded {n_samples} samples")

    # Convert targets to arrays
    target_names = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g", "Dry_Total_g", "GDM_g"]
    y = np.array([[t[name] for name in target_names] for t in targets])

    # Test different K values
    K_values = [1, 3, 5, 7, 10, 15, 20]

    results = {}
    for K in K_values:
        print(f"\n--- Testing K={K} ---")

        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = {name: [] for name in target_names}

        for fold, (train_idx, val_idx) in enumerate(kf.split(features)):
            # Build index on training data only
            train_features = features[train_idx].copy()
            faiss.normalize_L2(train_features)

            index = faiss.IndexFlatIP(train_features.shape[1])
            index.add(train_features)

            # Query with validation data
            val_features = features[val_idx].copy()
            faiss.normalize_L2(val_features)

            # Get K nearest neighbors
            distances, indices = index.search(val_features, K)

            # Weighted prediction (distance-weighted average)
            # Convert IP similarity to weights
            weights = distances  # Already similarity scores
            weights = weights / weights.sum(axis=1, keepdims=True)  # Normalize

            # Get neighbor targets
            train_y = y[train_idx]
            pred = np.zeros((len(val_idx), len(target_names)))
            for i in range(len(val_idx)):
                neighbor_targets = train_y[indices[i]]
                pred[i] = (weights[i][:, None] * neighbor_targets).sum(axis=0)

            # Compute R² for each target
            val_y = y[val_idx]
            for j, name in enumerate(target_names):
                r2 = r2_score(val_y[:, j], pred[:, j])
                cv_scores[name].append(r2)

        # Average across folds
        mean_scores = {name: np.mean(scores) for name, scores in cv_scores.items()}
        overall_mean = np.mean(list(mean_scores.values()))

        print(f"K={K}: Mean R² = {overall_mean:.4f}")
        for name, score in mean_scores.items():
            print(f"  {name}: {score:.4f}")

        results[K] = {
            "mean_r2": overall_mean,
            "per_target": mean_scores,
        }

    # Find best K
    best_K = max(results.keys(), key=lambda k: results[k]["mean_r2"])
    print(f"\nBest K: {best_K} with R² = {results[best_K]['mean_r2']:.4f}")

    # Save results
    results_file = DATA_DIR / "knn_cv_results_v28.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    vol.commit()

    return results, best_K


@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={"/data": vol},
    timeout=3600,
)
def hybrid_knn_model():
    """
    Hybrid approach: Combine parametric model with k-NN residual correction.
    Final = Model(x) + λ × (kNN(x) - Model(neighbors))
    """
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import KFold
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    import faiss
    import pickle

    print("=" * 60)
    print("Hybrid k-NN + Ridge Model")
    print("=" * 60)

    # Load features
    features_file = DATA_DIR / "knn_features_v28.pkl"
    with open(features_file, "rb") as f:
        data = pickle.load(f)

    features = data["features"]
    targets = data["targets"]

    n_samples = len(features)
    print(f"Loaded {n_samples} samples")

    # Convert targets to arrays
    target_names = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g", "Dry_Total_g", "GDM_g"]
    y = np.array([[t[name] for name in target_names] for t in targets])

    K = 5  # Use best K from previous evaluation
    lambda_values = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]

    results = {}
    for lam in lambda_values:
        print(f"\n--- Testing λ={lam} ---")

        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = {name: [] for name in target_names}

        for fold, (train_idx, val_idx) in enumerate(kf.split(features)):
            train_features = features[train_idx]
            val_features = features[val_idx]
            train_y = y[train_idx]
            val_y = y[val_idx]

            # Train Ridge model
            ridge = Ridge(alpha=1.0)
            ridge.fit(train_features, train_y)

            # Ridge predictions
            ridge_pred_val = ridge.predict(val_features)

            if lam > 0:
                # Build k-NN index
                train_feat_norm = train_features.copy()
                faiss.normalize_L2(train_feat_norm)
                index = faiss.IndexFlatIP(train_feat_norm.shape[1])
                index.add(train_feat_norm)

                # Get k-NN predictions for validation
                val_feat_norm = val_features.copy()
                faiss.normalize_L2(val_feat_norm)
                distances, indices = index.search(val_feat_norm, K)
                weights = distances / distances.sum(axis=1, keepdims=True)

                knn_pred_val = np.zeros_like(ridge_pred_val)
                ridge_pred_neighbors = np.zeros_like(ridge_pred_val)
                for i in range(len(val_idx)):
                    neighbor_targets = train_y[indices[i]]
                    knn_pred_val[i] = (weights[i][:, None] * neighbor_targets).sum(axis=0)

                    # Ridge prediction on neighbors
                    neighbor_ridge_pred = ridge.predict(train_features[indices[i]])
                    ridge_pred_neighbors[i] = (weights[i][:, None] * neighbor_ridge_pred).sum(axis=0)

                # Hybrid: Ridge + λ × (kNN - Ridge_neighbors)
                residual = knn_pred_val - ridge_pred_neighbors
                final_pred = ridge_pred_val + lam * residual
            else:
                final_pred = ridge_pred_val

            # Compute R²
            for j, name in enumerate(target_names):
                r2 = r2_score(val_y[:, j], final_pred[:, j])
                cv_scores[name].append(r2)

        mean_scores = {name: np.mean(scores) for name, scores in cv_scores.items()}
        overall_mean = np.mean(list(mean_scores.values()))

        print(f"λ={lam}: Mean R² = {overall_mean:.4f}")
        results[lam] = {
            "mean_r2": overall_mean,
            "per_target": mean_scores,
        }

    # Find best lambda
    best_lam = max(results.keys(), key=lambda l: results[l]["mean_r2"])
    print(f"\nBest λ: {best_lam} with R² = {results[best_lam]['mean_r2']:.4f}")

    # Save results
    results_file = DATA_DIR / "knn_hybrid_results_v28.json"
    with open(results_file, "w") as f:
        json.dump({str(k): v for k, v in results.items()}, f, indent=2)
    vol.commit()

    return results, best_lam


@app.local_entrypoint()
def main():
    """Run the full k-NN retrieval pipeline."""
    print("V28: k-NN Retrieval-Augmented Regression")
    print("=" * 60)

    # Step 1: Extract features and build index
    print("\nStep 1: Extracting features and building k-NN index...")
    data = extract_features_and_build_index.remote()

    # Step 2: Evaluate k-NN CV
    print("\nStep 2: Evaluating k-NN retrieval with CV...")
    cv_results, best_K = evaluate_knn_cv.remote()

    # Step 3: Hybrid model
    print("\nStep 3: Testing hybrid k-NN + Ridge model...")
    hybrid_results, best_lam = hybrid_knn_model.remote()

    print("\n" + "=" * 60)
    print("Pipeline complete!")
    print(f"Best k-NN K: {best_K}")
    print(f"Best Hybrid λ: {best_lam}")
    print("=" * 60)
