"""
kNN Residual Correction using DINOv2 Embeddings
================================================
Uses DINOv2 embeddings to find similar images and correct SAM3 predictions.
"""
import modal

app = modal.App("knn-residual-correction")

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
    timeout=3600,
    volumes={"/data": vol}
)
def generate_sam3_train_predictions():
    """Generate SAM3 predictions on all train images."""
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
    from transformers import Sam3Processor, Sam3Model

    DATA_DIR = Path("/data")
    SAM3_WEIGHTS = DATA_DIR / "sam3_weights"
    MODEL_WEIGHTS_DIR = DATA_DIR  # Fulldata models are in root
    OUTPUT_DIR = DATA_DIR / "knn_correction"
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

    # SAM3 Attention Model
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

    # Load SAM3 Attention models
    print("Loading SAM3 Attention models...")
    sam3_attention_models = []
    for fold in range(5):
        model = SAM3AttentionModel()
        weight_path = MODEL_WEIGHTS_DIR / f"sam3_attention_fulldata_fold{fold}.pth"
        if weight_path.exists():
            state_dict = torch.load(weight_path, map_location=DEVICE)
            model.load_state_dict(state_dict)
            model = model.to(DEVICE)
            model.eval()
            sam3_attention_models.append(model)
            print(f"  Loaded fold {fold}")
    print(f"Loaded {len(sam3_attention_models)} models")

    # Load train data
    print("Loading train data...")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    print(f"Train samples: {len(train_df)}")

    # Get unique images
    unique_images = train_df["image_path"].unique().tolist()
    print(f"Unique train images: {len(unique_images)}")

    # Generate predictions
    print("Generating predictions on train images...")
    train_predictions = {}
    train_targets = {}

    for img_rel_path in tqdm(unique_images):
        img_path = DATA_DIR / img_rel_path

        # Get image data
        img_rgb, img_tensor = preprocess_image(img_path)
        masks = get_sam3_masks(img_rgb, sam3_model, sam3_processor, DEVICE)
        masks_stacked = np.stack([masks['grass'], masks['clover'], masks['dead'], masks['plant']], axis=0)
        masks_tensor = torch.tensor(masks_stacked, dtype=torch.float32)

        img_batch = img_tensor.unsqueeze(0).to(DEVICE)
        masks_batch = masks_tensor.unsqueeze(0).to(DEVICE)

        # Ensemble prediction
        fold_preds = []
        with torch.no_grad():
            for model in sam3_attention_models:
                pred = model(img_batch, masks_batch).cpu().numpy()[0]
                fold_preds.append(pred)

        # Average in log space
        log_preds = [np.log1p(np.clip(p, 0, None)) for p in fold_preds]
        avg_log = np.mean(log_preds, axis=0)
        avg_pred = np.expm1(avg_log)

        # Apply constraints
        avg_pred = np.clip(avg_pred, 0, None)
        avg_pred[3] = avg_pred[0] + avg_pred[2]  # GDM = Green + Clover
        avg_pred[4] = avg_pred[0] + avg_pred[1] + avg_pred[2]  # Total

        train_predictions[img_rel_path] = avg_pred

        # Get true targets for this image
        img_df = train_df[train_df["image_path"] == img_rel_path]
        true_targets = np.zeros(5)
        for _, row in img_df.iterrows():
            target_name = row["target_name"]
            target_idx = TARGET_NAMES.index(target_name)
            true_targets[target_idx] = row["target"]
        train_targets[img_rel_path] = true_targets

        # Clear cache periodically
        if len(train_predictions) % 50 == 0:
            torch.cuda.empty_cache()

    # Save results
    print("Saving predictions...")
    np.savez(
        OUTPUT_DIR / "sam3_train_predictions.npz",
        predictions=train_predictions,
        targets=train_targets,
        target_names=TARGET_NAMES
    )

    vol.commit()

    # Compute and print statistics
    print("\nPrediction statistics:")
    all_preds = np.array(list(train_predictions.values()))
    all_targets = np.array(list(train_targets.values()))

    for i, name in enumerate(TARGET_NAMES):
        pred_vals = all_preds[:, i]
        true_vals = all_targets[:, i]
        # R² in log space
        log_pred = np.log1p(pred_vals)
        log_true = np.log1p(true_vals)
        ss_res = np.sum((log_true - log_pred) ** 2)
        ss_tot = np.sum((log_true - np.mean(log_true)) ** 2)
        r2 = 1 - ss_res / ss_tot
        print(f"  {name}: R² (log) = {r2:.4f}, mean_pred={pred_vals.mean():.2f}, mean_true={true_vals.mean():.2f}")

    print("\nDone!")
    return {"num_images": len(train_predictions)}


@app.function(
    image=image,
    gpu="T4",
    timeout=1800,
    volumes={"/data": vol}
)
def compute_knn_correction():
    """Compute kNN residual correction."""
    import torch
    import timm
    import numpy as np
    import pandas as pd
    import cv2
    from pathlib import Path
    from tqdm import tqdm
    from sklearn.neighbors import NearestNeighbors

    DATA_DIR = Path("/data")
    OUTPUT_DIR = DATA_DIR / "knn_correction"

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

    # Load SAM3 train predictions
    print("Loading SAM3 train predictions...")
    train_data = np.load(OUTPUT_DIR / "sam3_train_predictions.npz", allow_pickle=True)
    train_predictions = train_data['predictions'].item()
    train_targets = train_data['targets'].item()
    print(f"Loaded predictions for {len(train_predictions)} images")

    # Extract DINOv2 embeddings for train
    print("Extracting DINOv2 embeddings for train...")
    train_embeddings = {}
    train_residuals = {}

    for img_path in tqdm(train_predictions.keys()):
        full_path = DATA_DIR / img_path
        if full_path.exists():
            emb = get_embedding(full_path)
            train_embeddings[img_path] = emb

            # Compute residuals in log1p space
            pred = train_predictions[img_path]
            true = train_targets[img_path]
            residual = np.log1p(true) - np.log1p(np.clip(pred, 0, None))
            train_residuals[img_path] = residual

    print(f"Extracted embeddings for {len(train_embeddings)} train images")

    # Load test data
    print("Loading test data...")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Extract DINOv2 embeddings for test
    print("Extracting DINOv2 embeddings for test...")
    test_embeddings = {}
    for img_path in tqdm(test_images):
        full_path = DATA_DIR / img_path
        if full_path.exists():
            emb = get_embedding(full_path)
            test_embeddings[img_path] = emb

    # Build kNN index
    print("Building kNN index...")
    train_paths = list(train_embeddings.keys())
    train_emb_matrix = np.array([train_embeddings[p] for p in train_paths])
    train_res_matrix = np.array([train_residuals[p] for p in train_paths])

    # Normalize embeddings for cosine similarity
    train_emb_norm = train_emb_matrix / (np.linalg.norm(train_emb_matrix, axis=1, keepdims=True) + 1e-8)

    nn = NearestNeighbors(n_neighbors=50, metric='cosine')
    nn.fit(train_emb_norm)

    # Compute kNN corrections for test
    print("Computing kNN corrections for test...")
    knn_corrections = {}

    for img_path in test_images:
        if img_path not in test_embeddings:
            continue

        test_emb = test_embeddings[img_path]
        test_emb_norm = test_emb / (np.linalg.norm(test_emb) + 1e-8)

        # Find nearest neighbors
        distances, indices = nn.kneighbors([test_emb_norm])

        # Compute weighted average residual
        # Use inverse distance weighting
        weights = 1.0 / (distances[0] + 1e-8)
        weights = weights / weights.sum()

        weighted_residual = np.zeros(5)
        for i, idx in enumerate(indices[0]):
            weighted_residual += weights[i] * train_res_matrix[idx]

        # Apply shrinkage to avoid over-correction
        shrinkage = 0.7
        knn_corrections[img_path] = weighted_residual * shrinkage

    # Save results
    print("Saving kNN corrections...")
    np.savez(
        OUTPUT_DIR / "knn_corrections.npz",
        corrections=knn_corrections,
        train_embeddings=train_embeddings,
        test_embeddings=test_embeddings
    )

    vol.commit()

    print("\nkNN correction statistics:")
    for img_path, correction in knn_corrections.items():
        print(f"  {img_path}:")
        for i, name in enumerate(TARGET_NAMES):
            print(f"    {name}: correction = {correction[i]:.4f}")

    print("\nDone!")
    return {"num_test": len(knn_corrections)}


@app.local_entrypoint()
def main():
    # Step 1: Generate SAM3 predictions on train
    print("=" * 60)
    print("Step 1: Generating SAM3 predictions on train")
    print("=" * 60)
    result1 = generate_sam3_train_predictions.remote()
    print(f"Result: {result1}")

    # Step 2: Compute kNN corrections
    print("\n" + "=" * 60)
    print("Step 2: Computing kNN corrections")
    print("=" * 60)
    result2 = compute_knn_correction.remote()
    print(f"Result: {result2}")
