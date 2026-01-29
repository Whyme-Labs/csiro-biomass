"""
V27: VLM Feature Injection using Qwen3-VL
==========================================
Strategy: Use Qwen3-VL to extract semantic features from pasture images.
The VLM can identify:
- Plant species (clover trifoliate leaves, grass types)
- Vegetation density (sparse, moderate, dense)
- Color distribution (green vs dead/brown)
- Growth stage and health indicators

Pipeline:
1. Generate structured captions for all images using Qwen3-VL
2. Extract DINOv2 frozen features
3. Combine VLM text embeddings with DINOv2 features
4. Train Ridge/XGBoost regressor on fused features

This addresses the "Species Gap" where visual features alone may miss
semantic cues like clover's trifoliate leaves.
"""

import modal
import os
import json
import gc
from pathlib import Path

# Modal configuration
app = modal.App("dinov2-v27-vlm-features")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = Path("/data")

# Image with all required dependencies
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.4.0",
        "torchvision==0.19.0",
        "transformers>=4.57.0",
        "accelerate",
        "timm",
        "pandas",
        "numpy",
        "scikit-learn",
        "Pillow",
        "opencv-python-headless",
        "tqdm",
        "einops",
        "safetensors",
        "qwen-vl-utils",  # For Qwen3-VL image processing
        "xgboost",
    )
    .run_commands("pip install flash-attn --no-build-isolation || true")
)

# VLM prompt for structured pasture analysis
VLM_PROMPT = """Analyze this pasture/grassland image for biomass estimation. Provide a structured analysis:

1. SPECIES: What plant types do you see? (e.g., clover, grass, fescue, lucerne, phalaris, mixed)
2. CLOVER_PRESENCE: Is clover visible? (none, sparse, moderate, abundant) Look for trifoliate (3-leaf) patterns.
3. GREEN_DENSITY: How much green/living vegetation? (sparse <25%, moderate 25-50%, dense 50-75%, very_dense >75%)
4. DEAD_DENSITY: How much dead/brown material? (none, sparse, moderate, heavy)
5. GROWTH_STAGE: Vegetation maturity (seedling, vegetative, mature, senescing)
6. CANOPY_HEIGHT: Estimated height (short <10cm, medium 10-30cm, tall >30cm)
7. GROUND_COVER: Percentage of soil visible (high_bare >50%, moderate_bare 20-50%, low_bare <20%)

Format your response as JSON:
{"species": "...", "clover_presence": "...", "green_density": "...", "dead_density": "...", "growth_stage": "...", "canopy_height": "...", "ground_cover": "..."}"""


@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={"/data": vol},
    timeout=7200,  # 2 hours for caption generation
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def generate_vlm_captions():
    """Generate structured captions for all training images using Qwen3-VL."""
    import torch
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    from PIL import Image
    import pandas as pd
    from tqdm import tqdm
    import json

    print("=" * 60)
    print("V27: VLM Feature Extraction with Qwen3-VL")
    print("=" * 60)

    # Load the model - using smallest 2B version for speed
    print("\nLoading Qwen3-VL-2B-Instruct...")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen3-VL-2B-Instruct",
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-2B-Instruct")
    print(f"Model loaded on {model.device}")

    # Load training data
    train_csv = DATA_DIR / "train.csv"
    if not train_csv.exists():
        # Try alternate location
        train_csv = Path("/kaggle/input/csiro-biomass/train.csv")

    train_df = pd.read_csv(train_csv)
    unique_images = train_df["image_path"].unique().tolist()
    print(f"Processing {len(unique_images)} unique images")

    # Check for existing captions
    captions_file = DATA_DIR / "vlm_captions_qwen3.json"
    if captions_file.exists():
        with open(captions_file) as f:
            existing_captions = json.load(f)
        print(f"Loaded {len(existing_captions)} existing captions")
    else:
        existing_captions = {}

    # Generate captions for remaining images
    captions = existing_captions.copy()
    images_to_process = [img for img in unique_images if img not in captions]
    print(f"Need to process {len(images_to_process)} new images")

    for img_path in tqdm(images_to_process, desc="Generating captions"):
        try:
            # Construct full path - image_path is like "train/ID123.jpg"
            full_path = str(DATA_DIR / img_path)

            # Load image
            if not Path(full_path).exists():
                print(f"WARNING: Image not found: {full_path}")
                continue
            image = Image.open(full_path).convert("RGB")

            # Prepare message with image
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": VLM_PROMPT},
                    ],
                }
            ]

            # Process and generate
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            inputs = inputs.to(model.device)

            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=False,  # Deterministic for reproducibility
                )

            # Decode output
            generated_ids_trimmed = [
                out_ids[len(in_ids):]
                for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]

            # Try to parse as JSON
            try:
                # Extract JSON from response
                json_start = output_text.find("{")
                json_end = output_text.rfind("}") + 1
                if json_start >= 0 and json_end > json_start:
                    json_str = output_text[json_start:json_end]
                    parsed = json.loads(json_str)
                    captions[img_path] = {
                        "raw": output_text,
                        "parsed": parsed,
                    }
                else:
                    captions[img_path] = {"raw": output_text, "parsed": None}
            except json.JSONDecodeError:
                captions[img_path] = {"raw": output_text, "parsed": None}

            # Save periodically
            if len(captions) % 100 == 0:
                with open(captions_file, "w") as f:
                    json.dump(captions, f, indent=2)
                vol.commit()
                print(f"  Saved {len(captions)} captions")

        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            captions[img_path] = {"error": str(e)}

    # Final save
    with open(captions_file, "w") as f:
        json.dump(captions, f, indent=2)
    vol.commit()
    print(f"\nSaved {len(captions)} total captions to {captions_file}")

    # Print statistics
    parsed_count = sum(1 for c in captions.values() if c.get("parsed"))
    print(f"Successfully parsed: {parsed_count}/{len(captions)} ({100*parsed_count/len(captions):.1f}%)")

    return captions


@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={"/data": vol},
    timeout=3600,
)
def extract_dinov2_features():
    """Extract frozen DINOv2 features for all images."""
    import torch
    import torch.nn as nn
    import timm
    import cv2
    import numpy as np
    import pandas as pd
    from tqdm import tqdm

    print("=" * 60)
    print("Extracting DINOv2 Frozen Features")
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

    # Get image size
    IMG_SIZE = 518  # Standard DINOv2 size

    # Load training data
    train_csv = DATA_DIR / "train.csv"
    if not train_csv.exists():
        train_csv = Path("/kaggle/input/csiro-biomass/train.csv")
    train_df = pd.read_csv(train_csv)
    unique_images = train_df["image_path"].unique().tolist()
    print(f"Processing {len(unique_images)} images")

    # Check for existing features
    features_file = DATA_DIR / "dinov2_features.npz"
    if features_file.exists():
        existing = np.load(features_file, allow_pickle=True)
        existing_features = dict(existing["features"].item())
        print(f"Loaded {len(existing_features)} existing features")
    else:
        existing_features = {}

    # Extract features for remaining images
    features = existing_features.copy()
    images_to_process = [img for img in unique_images if img not in features]
    print(f"Need to process {len(images_to_process)} new images")

    # ImageNet normalization
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    with torch.no_grad():
        for img_path in tqdm(images_to_process, desc="Extracting features"):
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
                features[img_path] = feat.cpu().numpy().squeeze()

            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                features[img_path] = np.zeros(1024)

    # Save features
    np.savez(features_file, features=features)
    vol.commit()
    print(f"\nSaved {len(features)} features to {features_file}")

    return features


def encode_vlm_features(captions: dict) -> dict:
    """Encode VLM captions as numerical features."""
    import numpy as np

    # Define categorical mappings
    clover_map = {"none": 0, "sparse": 1, "moderate": 2, "abundant": 3}
    density_map = {"sparse": 0.125, "moderate": 0.375, "dense": 0.625, "very_dense": 0.875}
    dead_map = {"none": 0, "sparse": 0.25, "moderate": 0.5, "heavy": 0.75}
    growth_map = {"seedling": 0, "vegetative": 1, "mature": 2, "senescing": 3}
    height_map = {"short": 0, "medium": 1, "tall": 2}
    bare_map = {"high_bare": 0.75, "moderate_bare": 0.35, "low_bare": 0.1}

    # Species one-hot (common types)
    species_list = ["clover", "grass", "fescue", "lucerne", "phalaris", "mixed"]

    encoded = {}
    for img_path, caption_data in captions.items():
        if caption_data.get("parsed"):
            parsed = caption_data["parsed"]
            feat = []

            # Clover presence (0-3)
            clover = parsed.get("clover_presence", "none").lower()
            feat.append(clover_map.get(clover, 0))

            # Green density (0-1)
            green = parsed.get("green_density", "moderate").lower()
            for k, v in density_map.items():
                if k in green:
                    feat.append(v)
                    break
            else:
                feat.append(0.5)

            # Dead density (0-1)
            dead = parsed.get("dead_density", "none").lower()
            feat.append(dead_map.get(dead, 0))

            # Growth stage (0-3)
            growth = parsed.get("growth_stage", "vegetative").lower()
            feat.append(growth_map.get(growth, 1))

            # Canopy height (0-2)
            height = parsed.get("canopy_height", "medium").lower()
            feat.append(height_map.get(height, 1))

            # Ground cover (0-1)
            bare = parsed.get("ground_cover", "low_bare").lower()
            for k, v in bare_map.items():
                if k in bare:
                    feat.append(v)
                    break
            else:
                feat.append(0.2)

            # Species one-hot
            species = parsed.get("species", "").lower()
            for sp in species_list:
                feat.append(1.0 if sp in species else 0.0)

            encoded[img_path] = np.array(feat, dtype=np.float32)
        else:
            # Default features for unparsed captions
            encoded[img_path] = np.zeros(12, dtype=np.float32)

    return encoded


@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={"/data": vol},
    timeout=3600,
)
def train_fused_regressor():
    """Train regressor on fused DINOv2 + VLM features."""
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score
    import xgboost as xgb
    import json
    import pickle

    print("=" * 60)
    print("Training Fused DINOv2 + VLM Regressor")
    print("=" * 60)

    # Load VLM captions
    captions_file = DATA_DIR / "vlm_captions_qwen3.json"
    with open(captions_file) as f:
        captions = json.load(f)
    print(f"Loaded {len(captions)} captions")

    # Encode VLM features
    vlm_features = encode_vlm_features(captions)
    print(f"Encoded {len(vlm_features)} VLM feature vectors")

    # Load DINOv2 features
    features_file = DATA_DIR / "dinov2_features.npz"
    dinov2_data = np.load(features_file, allow_pickle=True)
    dinov2_features = dict(dinov2_data["features"].item())
    print(f"Loaded {len(dinov2_features)} DINOv2 features")

    # Load training data
    train_csv = DATA_DIR / "train.csv"
    if not train_csv.exists():
        train_csv = Path("/kaggle/input/csiro-biomass/train.csv")
    train_df = pd.read_csv(train_csv)

    # Pivot to get targets per image
    targets_wide = train_df.pivot(
        index="image_path", columns="target_name", values="target"
    ).reset_index()

    # Build feature matrix
    X_dino = []
    X_vlm = []
    y_dict = {col: [] for col in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g", "Dry_Total_g", "GDM_g"]}
    image_paths = []

    for _, row in targets_wide.iterrows():
        img_path = row["image_path"]
        if img_path in dinov2_features and img_path in vlm_features:
            X_dino.append(dinov2_features[img_path])
            X_vlm.append(vlm_features[img_path])
            for col in y_dict.keys():
                y_dict[col].append(row[col])
            image_paths.append(img_path)

    X_dino = np.array(X_dino)
    X_vlm = np.array(X_vlm)
    X_fused = np.concatenate([X_dino, X_vlm], axis=1)
    print(f"\nFeature shapes: DINOv2={X_dino.shape}, VLM={X_vlm.shape}, Fused={X_fused.shape}")

    # Train models for each target
    results = {}
    models = {}

    for target_name, y_list in y_dict.items():
        y = np.array(y_list)
        print(f"\n--- Training for {target_name} ---")

        # 5-fold CV
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores_ridge = []
        cv_scores_xgb = []
        cv_scores_dino_only = []

        for fold, (train_idx, val_idx) in enumerate(kf.split(X_fused)):
            X_train, X_val = X_fused[train_idx], X_fused[val_idx]
            X_train_dino, X_val_dino = X_dino[train_idx], X_dino[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)

            scaler_dino = StandardScaler()
            X_train_dino_scaled = scaler_dino.fit_transform(X_train_dino)
            X_val_dino_scaled = scaler_dino.transform(X_val_dino)

            # Ridge on fused
            ridge = Ridge(alpha=1.0)
            ridge.fit(X_train_scaled, y_train)
            pred_ridge = ridge.predict(X_val_scaled)
            r2_ridge = r2_score(y_val, pred_ridge)
            cv_scores_ridge.append(r2_ridge)

            # XGBoost on fused
            xgb_model = xgb.XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
            )
            xgb_model.fit(X_train_scaled, y_train)
            pred_xgb = xgb_model.predict(X_val_scaled)
            r2_xgb = r2_score(y_val, pred_xgb)
            cv_scores_xgb.append(r2_xgb)

            # Ridge on DINOv2 only (baseline)
            ridge_dino = Ridge(alpha=1.0)
            ridge_dino.fit(X_train_dino_scaled, y_train)
            pred_dino = ridge_dino.predict(X_val_dino_scaled)
            r2_dino = r2_score(y_val, pred_dino)
            cv_scores_dino_only.append(r2_dino)

        mean_ridge = np.mean(cv_scores_ridge)
        mean_xgb = np.mean(cv_scores_xgb)
        mean_dino = np.mean(cv_scores_dino_only)

        print(f"  DINOv2-only Ridge R²: {mean_dino:.4f}")
        print(f"  Fused Ridge R²: {mean_ridge:.4f} (Gain: {mean_ridge - mean_dino:+.4f})")
        print(f"  Fused XGBoost R²: {mean_xgb:.4f} (Gain: {mean_xgb - mean_dino:+.4f})")

        results[target_name] = {
            "dino_only": mean_dino,
            "fused_ridge": mean_ridge,
            "fused_xgb": mean_xgb,
            "ridge_gain": mean_ridge - mean_dino,
            "xgb_gain": mean_xgb - mean_dino,
        }

        # Train final model on all data
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_fused)

        final_model = xgb.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)
        final_model.fit(X_scaled, y)

        models[target_name] = {
            "model": final_model,
            "scaler": scaler,
        }

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY: VLM Feature Contribution")
    print("=" * 60)

    avg_dino = np.mean([r["dino_only"] for r in results.values()])
    avg_fused = np.mean([r["fused_xgb"] for r in results.values()])
    avg_gain = avg_fused - avg_dino

    print(f"Average DINOv2-only R²: {avg_dino:.4f}")
    print(f"Average Fused XGBoost R²: {avg_fused:.4f}")
    print(f"Average Gain from VLM: {avg_gain:+.4f}")

    if avg_gain > 0.01:
        print("\nVLM features provide meaningful improvement!")
    else:
        print("\nVLM features provide minimal/no improvement.")

    # Save results and models
    results_file = DATA_DIR / "vlm_fusion_results.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)

    models_file = DATA_DIR / "vlm_fusion_models.pkl"
    with open(models_file, "wb") as f:
        pickle.dump(models, f)

    vol.commit()
    print(f"\nResults saved to {results_file}")
    print(f"Models saved to {models_file}")

    return results


@app.local_entrypoint()
def main():
    """Run the full VLM feature extraction and training pipeline."""
    print("V27: VLM Feature Injection Pipeline")
    print("=" * 60)

    # Step 1: Generate VLM captions
    print("\nStep 1: Generating VLM captions with Qwen3-VL...")
    captions = generate_vlm_captions.remote()

    # Step 2: Extract DINOv2 features
    print("\nStep 2: Extracting DINOv2 frozen features...")
    dinov2_features = extract_dinov2_features.remote()

    # Step 3: Train fused regressor
    print("\nStep 3: Training fused regressor...")
    results = train_fused_regressor.remote()

    print("\n" + "=" * 60)
    print("Pipeline complete!")
    print("=" * 60)
