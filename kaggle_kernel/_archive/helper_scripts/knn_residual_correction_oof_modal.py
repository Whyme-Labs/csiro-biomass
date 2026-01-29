"""
kNN Residual Correction using Proper OOF Predictions
====================================================
FIXED VERSION: Uses sam3_attention_fold*.pth (proper CV models)
instead of fulldata models. Each train image is predicted by a model
that did NOT see it during training.

Key fix: For OOF predictions, we use the exact same KFold splits
(seed=42) that were used during training.
"""
import modal

app = modal.App("knn-residual-correction-oof")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.0", "torchvision", extra_options="--index-url https://download.pytorch.org/whl/cu121")
    .pip_install("timm>=1.0.0", "numpy", "pandas", "scikit-learn", "opencv-python-headless", "tqdm", "Pillow")
    # Install transformers dev for SAM3 support
    .pip_install(
        "typing_extensions>=4.15.0",
        "packaging>=25.0",
        "filelock>=3.20.0",
        "fsspec>=2025.12.0",
        "tqdm>=4.67.0",
        "requests>=2.32.0",
        "safetensors>=0.7.0",
        "huggingface_hub>=0.29.0",
        "tokenizers>=0.22.0",
    )
    .pip_install("transformers", pre=True)  # Install pre-release with SAM3
)

vol = modal.Volume.from_name("biomass-data", create_if_missing=True)


@app.function(
    image=image,
    gpu="A10G",
    timeout=7200,
    volumes={"/data": vol}
)
def generate_oof_predictions():
    """
    Generate OOF (Out-of-Fold) predictions on all train images.

    CRITICAL: Each image is predicted by the fold model where it was
    in the VALIDATION set (i.e., the model never saw this image during training).

    This gives us proper residuals with real signal for kNN correction.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import timm
    import numpy as np
    import pandas as pd
    import cv2
    from pathlib import Path
    from tqdm import tqdm
    from PIL import Image
    from sklearn.model_selection import KFold
    from transformers import Sam3Processor, Sam3Model

    DATA_DIR = Path("/data")
    SAM3_WEIGHTS = DATA_DIR / "sam3_weights"
    MODEL_WEIGHTS_DIR = DATA_DIR  # Fold models are in root
    OUTPUT_DIR = DATA_DIR / "knn_correction_oof"
    OUTPUT_DIR.mkdir(exist_ok=True)

    DEVICE = "cuda"
    IMAGE_SIZE = 384
    TARGET_NAMES = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]

    MEAN = np.array([0.485, 0.456, 0.406])
    STD = np.array([0.229, 0.224, 0.225])

    CONCEPT_PROMPTS = {
        "grass": "green grass",
        "clover": "clover plant",
        "dead": "dead brown vegetation",
        "plant": "plant vegetation"
    }

    # SAM3 Attention Model - EXACT same architecture as training
    class SpatialAttentionModule(nn.Module):
        def __init__(self, num_masks=4, feature_size=12):
            super().__init__()
            self.feature_size = feature_size
            self.mask_weights = nn.Parameter(torch.ones(num_masks) / num_masks)
            self.refine = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(16, 1, 1),
                nn.Sigmoid()
            )

        def forward(self, masks):
            weights = F.softmax(self.mask_weights, dim=0)
            combined = (masks * weights.view(1, -1, 1, 1)).sum(dim=1, keepdim=True)
            combined = F.interpolate(combined, size=(self.feature_size, self.feature_size),
                                      mode='bilinear', align_corners=False)
            attention = self.refine(combined)
            attention = 0.5 + 0.5 * attention
            return attention

    class SAM3AttentionModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = timm.create_model(
                "convnext_base.fb_in22k_ft_in1k",
                pretrained=False,
                num_classes=0,
                features_only=True,
                out_indices=[3]
            )
            self.spatial_attention = SpatialAttentionModule(num_masks=4, feature_size=12)
            self.pool = nn.AdaptiveAvgPool2d(1)
            feat_dim = 1024
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.3),
                nn.Linear(feat_dim, 512),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(512, 128),
                nn.GELU(),
                nn.Linear(128, 5)
            )

        def forward(self, images, masks):
            features = self.backbone(images)[0]
            attention = self.spatial_attention(masks)
            features = features * attention
            pooled = self.pool(features)
            output = self.head(pooled)
            return output

    def get_sam3_masks(image_np, sam3_model, sam3_processor, device):
        """Get SAM3 segmentation masks."""
        pil_image = Image.fromarray(image_np)
        masks_dict = {}

        for category, prompt in CONCEPT_PROMPTS.items():
            try:
                inputs = sam3_processor(images=pil_image, text=prompt, return_tensors="pt").to(device)
                with torch.no_grad():
                    outputs = sam3_model(**inputs)

                results = sam3_processor.post_process_instance_segmentation(
                    outputs, threshold=0.3, mask_threshold=0.5,
                    target_sizes=[(IMAGE_SIZE, IMAGE_SIZE)]
                )[0]

                if len(results["masks"]) > 0:
                    combined_mask = results["masks"].any(dim=0).float().cpu().numpy()
                else:
                    combined_mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)

                masks_dict[category] = combined_mask
            except Exception:
                masks_dict[category] = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)

        return masks_dict

    def preprocess_image(img_path):
        """Preprocess image for ConvNeXt."""
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        img_normalized = img.astype(np.float32) / 255.0
        img_normalized = (img_normalized - MEAN) / STD
        img_tensor = torch.tensor(np.transpose(img_normalized, (2, 0, 1)).astype(np.float32))

        return img, img_tensor

    # Load SAM3
    print("Loading SAM3...")
    sam3_model = Sam3Model.from_pretrained(str(SAM3_WEIGHTS)).to(DEVICE)
    sam3_processor = Sam3Processor.from_pretrained(str(SAM3_WEIGHTS))
    sam3_model.eval()
    print("SAM3 loaded!")

    # Load all 5 fold models
    print("\nLoading SAM3 Attention fold models (proper CV models)...")
    fold_models = {}
    for fold in range(5):
        model = SAM3AttentionModel()
        # Use proper CV fold models, NOT fulldata models!
        weight_path = MODEL_WEIGHTS_DIR / f"sam3_attention_fold{fold}.pth"
        if weight_path.exists():
            state_dict = torch.load(weight_path, map_location=DEVICE)
            model.load_state_dict(state_dict)
            model = model.to(DEVICE)
            model.eval()
            fold_models[fold] = model
            print(f"  Loaded sam3_attention_fold{fold}.pth")
        else:
            print(f"  WARNING: {weight_path} not found!")
    print(f"Loaded {len(fold_models)} fold models")

    # Load train data
    print("\nLoading train data...")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    print(f"Train samples: {len(train_df)}")

    # Get unique images and create mapping
    unique_images = train_df["image_path"].unique().tolist()
    print(f"Unique train images: {len(unique_images)}")

    # Recreate EXACT same KFold splits used during training
    # CRITICAL: Must use same random_state=42 as training
    print("\nRecreating KFold splits with seed=42...")
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    all_indices = list(range(len(unique_images)))

    # Build mapping: image_path -> which fold it was in validation set
    image_to_val_fold = {}
    for fold, (train_idx, val_idx) in enumerate(kfold.split(all_indices)):
        for idx in val_idx:
            image_to_val_fold[unique_images[idx]] = fold
        print(f"  Fold {fold}: train={len(train_idx)}, val={len(val_idx)}")

    # Generate OOF predictions
    print("\n" + "="*60)
    print("Generating OOF predictions...")
    print("Each image predicted by the model that did NOT see it during training")
    print("="*60)

    oof_predictions = {}
    train_targets = {}

    for img_rel_path in tqdm(unique_images):
        img_path = DATA_DIR / img_rel_path

        # Get which fold this image was in validation set
        val_fold = image_to_val_fold[img_rel_path]

        # Get image data
        img_rgb, img_tensor = preprocess_image(img_path)
        masks = get_sam3_masks(img_rgb, sam3_model, sam3_processor, DEVICE)
        masks_stacked = np.stack([masks['grass'], masks['clover'], masks['dead'], masks['plant']], axis=0)
        masks_tensor = torch.tensor(masks_stacked, dtype=torch.float32)

        img_batch = img_tensor.unsqueeze(0).to(DEVICE)
        masks_batch = masks_tensor.unsqueeze(0).to(DEVICE)

        # Use ONLY the fold model where this image was in validation
        # This is the OOF prediction - model never saw this image during training
        fold_model = fold_models[val_fold]
        with torch.no_grad():
            pred = fold_model(img_batch, masks_batch).cpu().numpy()[0]

        # Clip and apply constraints
        pred = np.clip(pred, 0, None)
        pred[3] = pred[0] + pred[2]  # GDM = Green + Clover
        pred[4] = pred[0] + pred[1] + pred[2]  # Total

        oof_predictions[img_rel_path] = pred

        # Get true targets for this image
        img_df = train_df[train_df["image_path"] == img_rel_path]
        true_targets = np.zeros(5)
        for _, row in img_df.iterrows():
            target_name = row["target_name"]
            target_idx = TARGET_NAMES.index(target_name)
            true_targets[target_idx] = row["target"]
        train_targets[img_rel_path] = true_targets

        # Clear cache periodically
        if len(oof_predictions) % 50 == 0:
            torch.cuda.empty_cache()

    # Compute and print OOF statistics
    print("\n" + "="*60)
    print("OOF Prediction Statistics (should have REAL signal now!)")
    print("="*60)

    all_oof_preds = np.array(list(oof_predictions.values()))
    all_targets = np.array(list(train_targets.values()))

    # Compute residuals in log space
    residuals_log = np.log1p(all_targets) - np.log1p(all_oof_preds)

    for i, name in enumerate(TARGET_NAMES):
        pred_vals = all_oof_preds[:, i]
        true_vals = all_targets[:, i]

        # R² in log space
        log_pred = np.log1p(pred_vals)
        log_true = np.log1p(true_vals)
        ss_res = np.sum((log_true - log_pred) ** 2)
        ss_tot = np.sum((log_true - np.mean(log_true)) ** 2)
        r2 = 1 - ss_res / ss_tot

        # Residual statistics
        res = residuals_log[:, i]
        print(f"  {name}: OOF R² (log) = {r2:.4f}, residual mean={res.mean():.4f}, std={res.std():.4f}")

    # Compute weighted OOF R²
    weights = [0.1, 0.1, 0.1, 0.2, 0.5]
    weighted_r2 = 0
    for i, w in enumerate(weights):
        log_pred = np.log1p(all_oof_preds[:, i])
        log_true = np.log1p(all_targets[:, i])
        ss_res = np.sum((log_true - log_pred) ** 2)
        ss_tot = np.sum((log_true - np.mean(log_true)) ** 2)
        r2 = 1 - ss_res / ss_tot
        weighted_r2 += w * r2

    print(f"\n  Weighted OOF R² = {weighted_r2:.4f}")
    print("  (This should match ~0.62 validation R², NOT 0.92+ in-sample!)")

    # Save OOF predictions
    print("\nSaving OOF predictions...")
    np.savez(
        OUTPUT_DIR / "sam3_oof_predictions.npz",
        predictions=oof_predictions,
        targets=train_targets,
        target_names=TARGET_NAMES,
        image_to_val_fold=image_to_val_fold
    )

    vol.commit()
    print("OOF predictions saved!")

    return {
        "num_images": len(oof_predictions),
        "weighted_oof_r2": float(weighted_r2)
    }


@app.function(
    image=image,
    gpu="T4",
    timeout=1800,
    volumes={"/data": vol}
)
def compute_knn_corrections():
    """
    Compute kNN residual corrections using DINOv2 embeddings.

    Uses OOF residuals (from generate_oof_predictions) which have
    real signal since each prediction was made by a model that
    never saw the training image.
    """
    import torch
    import timm
    import numpy as np
    import pandas as pd
    import cv2
    from pathlib import Path
    from tqdm import tqdm
    from sklearn.neighbors import NearestNeighbors

    DATA_DIR = Path("/data")
    OOF_DIR = DATA_DIR / "knn_correction_oof"
    OUTPUT_DIR = OOF_DIR  # Save in same directory

    DEVICE = "cuda"
    IMAGE_SIZE = 518  # DINOv2 optimal size
    TARGET_NAMES = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]

    MEAN = np.array([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
    STD = np.array([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)

    # Load DINOv2 model
    print("Loading DINOv2...")
    dinov2_model = timm.create_model('vit_base_patch14_reg4_dinov2.lvd142m', pretrained=True, num_classes=0)
    dinov2_model = dinov2_model.to(DEVICE)
    dinov2_model.eval()
    print("DINOv2 loaded!")

    def get_embedding(img_path):
        """Get DINOv2 embedding for an image."""
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))[np.newaxis, ...]
        img = (img - MEAN) / STD
        img = torch.tensor(img, dtype=torch.float32).to(DEVICE)

        with torch.no_grad():
            embedding = dinov2_model(img).cpu().numpy()[0]
        return embedding

    # Load OOF predictions
    print("\nLoading OOF predictions...")
    oof_data = np.load(OOF_DIR / "sam3_oof_predictions.npz", allow_pickle=True)
    oof_predictions = oof_data['predictions'].item()
    train_targets = oof_data['targets'].item()
    print(f"Loaded OOF predictions for {len(oof_predictions)} images")

    # Compute residuals in log1p space
    train_residuals = {}
    for img_path in oof_predictions.keys():
        pred = oof_predictions[img_path]
        true = train_targets[img_path]
        residual = np.log1p(true) - np.log1p(np.clip(pred, 0, None))
        train_residuals[img_path] = residual

    # Extract DINOv2 embeddings for train
    print("\nExtracting DINOv2 embeddings for train...")
    train_embeddings = {}

    for img_path in tqdm(oof_predictions.keys()):
        full_path = DATA_DIR / img_path
        if full_path.exists():
            emb = get_embedding(full_path)
            train_embeddings[img_path] = emb

    print(f"Extracted embeddings for {len(train_embeddings)} train images")

    # Print residual statistics
    print("\nOOF Residual Statistics:")
    res_array = np.array(list(train_residuals.values()))
    for i, name in enumerate(TARGET_NAMES):
        print(f"  {name}: mean={res_array[:, i].mean():.4f}, std={res_array[:, i].std():.4f}")

    # Build kNN index
    print("\nBuilding kNN index...")
    train_paths = list(train_embeddings.keys())
    train_emb_matrix = np.array([train_embeddings[p] for p in train_paths])
    train_res_matrix = np.array([train_residuals[p] for p in train_paths])

    # Normalize embeddings for cosine similarity
    train_emb_norm = train_emb_matrix / (np.linalg.norm(train_emb_matrix, axis=1, keepdims=True) + 1e-8)

    nn_index = NearestNeighbors(n_neighbors=50, metric='cosine')
    nn_index.fit(train_emb_norm)
    print("kNN index built!")

    # Save embeddings and residuals for Kaggle inference
    print("\nSaving kNN data for Kaggle...")
    np.savez(
        OUTPUT_DIR / "knn_oof_corrections.npz",
        train_embeddings=train_embeddings,
        train_residuals=train_residuals,
        train_paths=train_paths,
        train_emb_matrix=train_emb_matrix,
        train_res_matrix=train_res_matrix
    )

    vol.commit()

    print("\nDone! kNN correction data saved.")
    print(f"Files saved to: {OUTPUT_DIR}")

    return {
        "num_train": len(train_embeddings),
        "residual_stats": {
            name: {"mean": float(res_array[:, i].mean()), "std": float(res_array[:, i].std())}
            for i, name in enumerate(TARGET_NAMES)
        }
    }


@app.local_entrypoint()
def main():
    # Step 1: Generate OOF predictions
    print("=" * 60)
    print("Step 1: Generating OOF predictions (using proper CV fold models)")
    print("=" * 60)
    result1 = generate_oof_predictions.remote()
    print(f"Result: {result1}")

    # Step 2: Compute kNN corrections
    print("\n" + "=" * 60)
    print("Step 2: Computing kNN corrections using OOF residuals")
    print("=" * 60)
    result2 = compute_knn_corrections.remote()
    print(f"Result: {result2}")
