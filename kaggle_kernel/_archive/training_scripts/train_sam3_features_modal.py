"""
Biomass Prediction with SAM 3 Feature Extraction
=================================================
Extract 3D features from SAM 3's vision encoder and use them for regression.
This is different from the mask approach - we use the actual feature maps.

Approach: Use SAM3's vision encoder to extract rich 3D feature representations,
then regress biomass directly from these features using a lightweight head.
"""
import modal

app = modal.App("train-biomass-sam3-features")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "git")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "accelerate",
        "timm", "opencv-python-headless", "pandas", "numpy<2", "tqdm",
        "scikit-learn", "albumentations", "safetensors"
    )
    .run_commands(
        "pip install git+https://github.com/huggingface/transformers.git"
    )
)

vol = modal.Volume.from_name("biomass-data", create_if_missing=True)


@app.function(
    image=image,
    gpu="A100",
    timeout=21600,
    volumes={"/data": vol}
)
def train_sam3_feature_extraction():
    """
    Extract 3D features from SAM 3's vision encoder for biomass regression.
    """
    import torch
    import torch.nn as nn
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from tqdm import tqdm
    from sklearn.model_selection import KFold
    from sklearn.metrics import r2_score
    import albumentations as A
    import gc
    from PIL import Image

    DATA_DIR = Path("/data")
    SAM3_WEIGHTS = DATA_DIR / "sam3_weights"
    DEVICE = "cuda"
    IMAGE_SIZE = 1024  # SAM3 expects 1024x1024

    # Load SAM 3
    print("Loading SAM 3 model for feature extraction...")
    from transformers import Sam3Processor, Sam3Model

    sam3_model = Sam3Model.from_pretrained(str(SAM3_WEIGHTS)).to(DEVICE)
    processor = Sam3Processor.from_pretrained(str(SAM3_WEIGHTS))
    sam3_model.eval()
    print("SAM 3 loaded successfully!")

    # Inspect the model architecture
    print("\n=== SAM 3 Architecture ===")
    print(f"Model type: {type(sam3_model)}")

    # Get the vision encoder
    if hasattr(sam3_model, 'vision_encoder'):
        vision_encoder = sam3_model.vision_encoder
        print(f"Vision encoder type: {type(vision_encoder)}")
    elif hasattr(sam3_model, 'image_encoder'):
        vision_encoder = sam3_model.image_encoder
        print(f"Image encoder type: {type(vision_encoder)}")
    else:
        # List all attributes
        print("Available attributes:")
        for attr in dir(sam3_model):
            if not attr.startswith('_'):
                print(f"  {attr}")
        vision_encoder = None

    def extract_sam3_features(image_np):
        """
        Extract 3D feature maps from SAM 3's vision encoder.
        Returns the encoder's output features (before mask decoder).
        """
        pil_image = Image.fromarray(image_np)

        # Process image for SAM3 with a dummy text prompt
        # We need text to get through the model, but we'll extract vision features
        inputs = processor(images=pil_image, text="plant", return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            # Method 1: Try to get image embeddings directly
            if hasattr(sam3_model, 'get_image_embeddings'):
                try:
                    image_embeddings = sam3_model.get_image_embeddings(inputs['pixel_values'])
                    return image_embeddings
                except:
                    pass

            # Method 2: Try vision_encoder or image_encoder
            if hasattr(sam3_model, 'vision_encoder'):
                try:
                    result = sam3_model.vision_encoder(inputs['pixel_values'])
                    # Handle different return types
                    if hasattr(result, 'last_hidden_state'):
                        return result.last_hidden_state
                    elif hasattr(result, 'image_embeds'):
                        return result.image_embeds
                    elif hasattr(result, 'hidden_states'):
                        return result.hidden_states[-1]
                    elif isinstance(result, tuple):
                        return result[0]
                    else:
                        # Inspect the object
                        for attr in dir(result):
                            if not attr.startswith('_'):
                                val = getattr(result, attr)
                                if hasattr(val, 'shape') and len(val.shape) >= 3:
                                    return val
                except Exception as e:
                    print(f"vision_encoder error: {e}")

            if hasattr(sam3_model, 'image_encoder'):
                try:
                    result = sam3_model.image_encoder(inputs['pixel_values'])
                    if hasattr(result, 'last_hidden_state'):
                        return result.last_hidden_state
                    elif hasattr(result, 'image_embeds'):
                        return result.image_embeds
                    elif isinstance(result, tuple):
                        return result[0]
                except Exception as e:
                    print(f"image_encoder error: {e}")

            # Method 3: Forward pass with hooks to capture encoder output
            image_embeddings = None

            def capture_hook(module, input, output):
                nonlocal image_embeddings
                if isinstance(output, tuple):
                    image_embeddings = output[0]
                else:
                    image_embeddings = output

            # Try to find the image encoder
            hook_handle = None
            for name, module in sam3_model.named_modules():
                if 'image_encoder' in name or 'vision_encoder' in name:
                    if not any(sub in name for sub in ['layer', 'block', 'norm', 'proj']):
                        hook_handle = module.register_forward_hook(capture_hook)
                        break

            if hook_handle is None:
                # Try pixel-level encoder
                for name, module in sam3_model.named_modules():
                    if 'pixel' in name.lower() and 'encoder' in name.lower():
                        hook_handle = module.register_forward_hook(capture_hook)
                        break

            # Forward pass
            outputs = sam3_model(**inputs)

            if hook_handle:
                hook_handle.remove()

            if image_embeddings is not None:
                return image_embeddings

            # Method 4: Extract from outputs
            if hasattr(outputs, 'image_embeddings'):
                return outputs.image_embeddings
            if hasattr(outputs, 'vision_hidden_states') and outputs.vision_hidden_states:
                return outputs.vision_hidden_states[-1]

            # Method 5: Use hidden states
            if hasattr(outputs, 'encoder_hidden_states') and outputs.encoder_hidden_states:
                return outputs.encoder_hidden_states[-1]

            raise ValueError("Cannot find image embeddings in SAM3")

        return image_embeddings

    # Test feature extraction on one image
    print("\n=== Testing Feature Extraction ===")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_img_path = train_df["image_path"].iloc[0]
    test_img = cv2.imread(str(DATA_DIR / test_img_path))
    test_img = cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB)
    test_img = cv2.resize(test_img, (IMAGE_SIZE, IMAGE_SIZE))

    # First, let's inspect the model structure
    print("\n=== Model Structure ===")
    for name, module in sam3_model.named_children():
        print(f"  {name}: {type(module).__name__}")

    # Check what vision encoder returns
    pil_image = Image.fromarray(test_img)
    inputs = processor(images=pil_image, text="plant", return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        if hasattr(sam3_model, 'vision_encoder'):
            result = sam3_model.vision_encoder(inputs['pixel_values'])
            print(f"\nVision encoder output type: {type(result)}")
            for attr in dir(result):
                if not attr.startswith('_'):
                    val = getattr(result, attr)
                    if hasattr(val, 'shape'):
                        print(f"  {attr}: {val.shape}")

    try:
        test_features = extract_sam3_features(test_img)
        print(f"\nExtracted feature shape: {test_features.shape}")
        feature_shape = test_features.shape
    except Exception as e:
        print(f"Error extracting features: {e}")

        # Alternative: Capture features from all encoder layers
        print("\nTrying to capture intermediate features...")
        pil_image = Image.fromarray(test_img)
        inputs = processor(images=pil_image, text="plant", return_tensors="pt").to(DEVICE)

        features_captured = {}

        def make_hook(name):
            def hook_fn(module, input, output):
                if isinstance(output, tuple):
                    features_captured[name] = output[0]
                elif hasattr(output, 'last_hidden_state'):
                    features_captured[name] = output.last_hidden_state
                else:
                    features_captured[name] = output
            return hook_fn

        hooks = []
        for name, module in sam3_model.named_modules():
            # Register hooks on key layers
            if any(x in name.lower() for x in ['encoder', 'backbone', 'patch_embed']):
                hooks.append(module.register_forward_hook(make_hook(name)))

        with torch.no_grad():
            outputs = sam3_model(**inputs)

        for h in hooks:
            h.remove()

        print(f"\nCaptured features from {len(features_captured)} layers:")
        for name, feat in features_captured.items():
            if hasattr(feat, 'shape'):
                print(f"  {name}: {feat.shape}")

        # Use the last good feature
        for name in reversed(list(features_captured.keys())):
            feat = features_captured[name]
            if hasattr(feat, 'shape') and len(feat.shape) == 4:
                test_features = feat
                feature_shape = feat.shape
                print(f"\nUsing features from: {name}")
                print(f"Feature shape: {feature_shape}")
                break

    # Load training data
    print("\n=== Loading Data ===")
    pivot_df = train_df.pivot_table(
        index=["image_path"], columns="target_name", values="target"
    ).reset_index()

    images_df = train_df.drop_duplicates('image_path')[['image_path', 'State', 'Species']].reset_index(drop=True)
    merged_df = pd.merge(images_df, pivot_df, on='image_path')

    unique_images = merged_df["image_path"].tolist()
    print(f"Unique images: {len(unique_images)}")

    # Pre-extract SAM3 features for all images
    print("\n=== Extracting SAM 3 Features for All Images ===")
    features_cache = {}

    for i, img_path in enumerate(tqdm(unique_images)):
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        features = extract_sam3_features(img)
        # Store as CPU tensor to save GPU memory
        features_cache[img_path] = features.cpu()

        if (i + 1) % 50 == 0:
            print(f"  Processed {i+1}/{len(unique_images)} images")
            torch.cuda.empty_cache()

    print(f"Cached features for {len(features_cache)} images")

    # Check feature dimensions
    sample_features = next(iter(features_cache.values()))
    print(f"Feature tensor shape: {sample_features.shape}")

    # Free SAM3 model memory
    del sam3_model, processor
    gc.collect()
    torch.cuda.empty_cache()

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

    class SAM3FeatureRegressor(nn.Module):
        """
        Regression model that takes SAM3 3D features as input.
        Handles both spatial (B,C,H,W) and sequence (B,seq,hidden) formats.
        """
        def __init__(self, feature_shape):
            super().__init__()
            self.feature_shape = feature_shape

            if len(feature_shape) == 4:
                # Spatial format: (B, C, H, W)
                _, feat_c, feat_h, feat_w = feature_shape
                self.is_spatial = True

                self.conv_layers = nn.Sequential(
                    nn.Conv2d(feat_c, 512, kernel_size=3, padding=1),
                    nn.BatchNorm2d(512),
                    nn.GELU(),
                    nn.Conv2d(512, 256, kernel_size=3, padding=1),
                    nn.BatchNorm2d(256),
                    nn.GELU(),
                    nn.AdaptiveAvgPool2d((1, 1)),
                    nn.Flatten()
                )
                hidden_dim = 256
            else:
                # Sequence format: (B, seq_len, hidden_dim) or (B, hidden_dim)
                self.is_spatial = False
                if len(feature_shape) == 3:
                    _, seq_len, hidden_dim = feature_shape
                    # Use attention pooling
                    self.attention = nn.Sequential(
                        nn.Linear(hidden_dim, 128),
                        nn.Tanh(),
                        nn.Linear(128, 1)
                    )
                    self.proj = nn.Linear(hidden_dim, 256)
                else:
                    _, hidden_dim = feature_shape
                    self.proj = nn.Linear(hidden_dim, 256)
                hidden_dim = 256

            self.head = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(hidden_dim, 128),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(128, 5)
            )

        def forward(self, x):
            if self.is_spatial:
                x = self.conv_layers(x)
            elif len(x.shape) == 3:
                # Attention pooling over sequence
                attn_weights = torch.softmax(self.attention(x), dim=1)
                x = (x * attn_weights).sum(dim=1)
                x = self.proj(x)
            else:
                x = self.proj(x)
            return self.head(x)

    class SAM3TransformerRegressor(nn.Module):
        """
        Transformer-based regression model for SAM3 features.
        Handles sequence format naturally.
        """
        def __init__(self, feature_shape):
            super().__init__()
            self.feature_shape = feature_shape

            if len(feature_shape) == 4:
                # Spatial format: flatten to sequence
                _, feat_c, feat_h, feat_w = feature_shape
                input_dim = feat_c
                num_tokens = feat_h * feat_w
                self.is_spatial = True
            elif len(feature_shape) == 3:
                _, num_tokens, input_dim = feature_shape
                self.is_spatial = False
            else:
                raise ValueError(f"Unsupported feature shape: {feature_shape}")

            hidden_dim = 256
            self.input_proj = nn.Linear(input_dim, hidden_dim)

            # Learnable positional embedding (use subset if sequence is too long)
            max_tokens = min(num_tokens, 1024)
            self.max_tokens = max_tokens
            self.pos_embed = nn.Parameter(torch.randn(1, max_tokens + 1, hidden_dim) * 0.02)

            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=8,
                dim_feedforward=512,
                dropout=0.1,
                batch_first=True
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)
            self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)

            self.head = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Dropout(0.3),
                nn.Linear(hidden_dim, 64),
                nn.GELU(),
                nn.Linear(64, 5)
            )

        def forward(self, x):
            B = x.shape[0]

            if self.is_spatial:
                # (B, C, H, W) -> (B, H*W, C)
                x = x.flatten(2).transpose(1, 2)

            # Subsample if sequence is too long
            if x.shape[1] > self.max_tokens:
                indices = torch.linspace(0, x.shape[1]-1, self.max_tokens).long().to(x.device)
                x = x[:, indices]

            x = self.input_proj(x)
            cls_tokens = self.cls_token.expand(B, -1, -1)
            x = torch.cat([cls_tokens, x], dim=1)
            x = x + self.pos_embed[:, :x.shape[1]]
            x = self.transformer(x)
            cls_output = x[:, 0]
            return self.head(cls_output)

    # Get feature dimensions
    sample_feat = sample_features
    print(f"\nSample feature shape (with batch): {sample_feat.shape}")

    # Store the shape for model creation
    feature_shape = tuple(sample_feat.shape)
    print(f"Feature shape for model: {feature_shape}")

    # Prepare targets
    y_full = np.column_stack([
        merged_df["Dry_Green_g"].values,
        merged_df["Dry_Dead_g"].values,
        merged_df["Dry_Clover_g"].values,
        merged_df["GDM_g"].values,
        merged_df["Dry_Total_g"].values
    ])

    # Use Random KFold (since GroupKFold doesn't correlate with LB)
    print("\n=== Using Random 5-Fold CV ===")
    print("(GroupKFold was found unreliable for this competition)")

    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []
    all_indices = list(range(len(unique_images)))

    # Test both CNN and Transformer approaches
    model_types = ['cnn', 'transformer']
    results_by_model = {}

    for model_type in model_types:
        print(f"\n{'='*60}")
        print(f"Testing {model_type.upper()} Model")
        print("="*60)

        fold_scores = []

        for fold, (train_idx, val_idx) in enumerate(kfold.split(all_indices)):
            print(f"\nFold {fold+1}/5: Train={len(train_idx)}, Val={len(val_idx)}")

            # Create model
            if model_type == 'cnn':
                model = SAM3FeatureRegressor(feature_shape).to(DEVICE)
            else:
                model = SAM3TransformerRegressor(feature_shape).to(DEVICE)

            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
            criterion = nn.HuberLoss()

            best_val_r2 = -float("inf")
            best_model_state = None
            patience = 8
            patience_counter = 0

            train_idx_arr = np.array(train_idx)

            for epoch in range(40):
                model.train()
                train_loss = 0
                np.random.shuffle(train_idx_arr)

                for i in range(0, len(train_idx_arr), 16):
                    batch_idx = train_idx_arr[i:i+16]

                    # Load cached features
                    batch_features = [features_cache[unique_images[j]] for j in batch_idx]
                    # Handle different feature formats
                    if batch_features[0].dim() == 4:  # (1, C, H, W)
                        features = torch.cat(batch_features, dim=0).to(DEVICE)
                    elif batch_features[0].dim() == 3:  # (1, seq, hidden)
                        features = torch.cat(batch_features, dim=0).to(DEVICE)
                    else:
                        features = torch.stack([f.squeeze(0) for f in batch_features]).to(DEVICE)

                    targets = torch.tensor(y_full[batch_idx], dtype=torch.float32).to(DEVICE)

                    optimizer.zero_grad()
                    outputs = model(features)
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
                    for i in range(0, len(val_idx), 16):
                        batch_idx = val_idx[i:i+16]

                        batch_features = [features_cache[unique_images[j]] for j in batch_idx]
                        if batch_features[0].dim() == 4:
                            features = torch.cat(batch_features, dim=0).to(DEVICE)
                        elif batch_features[0].dim() == 3:
                            features = torch.cat(batch_features, dim=0).to(DEVICE)
                        else:
                            features = torch.stack([f.squeeze(0) for f in batch_features]).to(DEVICE)

                        outputs = model(features).cpu().numpy()
                        val_preds.append(outputs)

                val_preds = np.vstack(val_preds)
                val_preds = np.clip(val_preds, 0, None)
                y_val = y_full[val_idx]

                val_r2, _ = weighted_r2_score(y_val, val_preds, verbose=(epoch % 10 == 0))

                if epoch % 10 == 0:
                    print(f"  Epoch {epoch+1}: loss={train_loss/len(train_idx)*16:.4f}, R²={val_r2:.4f}")

                if val_r2 > best_val_r2:
                    best_val_r2 = val_r2
                    best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"  Early stopping at epoch {epoch+1}")
                        break

            fold_scores.append(best_val_r2)
            print(f"  Fold {fold+1} Best R²: {best_val_r2:.4f}")

            # Save best model
            save_path = DATA_DIR / f"sam3_features_{model_type}_fold{fold}.pth"
            torch.save(best_model_state, save_path)

            del model, best_model_state
            gc.collect()
            torch.cuda.empty_cache()

        results_by_model[model_type] = {
            'scores': fold_scores,
            'mean': np.mean(fold_scores),
            'std': np.std(fold_scores)
        }

        print(f"\n{model_type.upper()} CV: {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")

    # Summary
    print("\n" + "="*60)
    print("SAM 3 FEATURE EXTRACTION RESULTS")
    print("="*60)

    for model_type, results in results_by_model.items():
        print(f"\n{model_type.upper()} Model:")
        for i, score in enumerate(results['scores']):
            print(f"  Fold {i+1}: {score:.4f}")
        print(f"  Mean: {results['mean']:.4f} ± {results['std']:.4f}")

    print("\n" + "="*60)
    print("COMPARISON")
    print("="*60)
    print("Previous approaches (Random 5-Fold):")
    print("  ConvNeXt-Base baseline: ~0.76")
    print("  SAM3 Masks (RGB+masks): ~0.60")
    print(f"\nSAM3 3D Features:")
    for model_type, results in results_by_model.items():
        print(f"  {model_type.upper()}: {results['mean']:.4f}")

    vol.commit()

    return {
        'cnn': results_by_model.get('cnn', {}),
        'transformer': results_by_model.get('transformer', {}),
        'feature_shape': feature_shape
    }


if __name__ == "__main__":
    with app.run():
        result = train_sam3_feature_extraction.remote()
        print(f"\nFinal: {result}")
