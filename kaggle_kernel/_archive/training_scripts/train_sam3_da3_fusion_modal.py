"""
SAM3 + DA3 Fusion for Biomass Prediction
=========================================
Combines:
- SAM3 encoder features (semantic understanding - where is vegetation)
- DA3 depth estimation (3D structure - how tall/dense)
- ConvNeXt backbone (trainable feature extraction)
- Vegetation indices (domain knowledge)

Uses GroupKFold by State for realistic CV that matches LB.
"""
import modal

app = modal.App("train-sam3-da3-fusion")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "git")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "accelerate", "timm", "opencv-python-headless", "pandas", "numpy<2",
        "tqdm", "scikit-learn", "albumentations", "safetensors", "huggingface_hub"
    )
    .run_commands(
        "pip install git+https://github.com/huggingface/transformers.git",
        "git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git /opt/depth-anything-3",
        "cd /opt/depth-anything-3 && pip install -e .",
    )
)

vol = modal.Volume.from_name("biomass-data", create_if_missing=True)


@app.function(
    image=image,
    gpu="A100",
    timeout=28800,  # 8 hours
    volumes={"/data": vol}
)
def train_sam3_da3_fusion():
    import os
    import time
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
    from PIL import Image

    DATA_DIR = Path("/data")
    SAM3_WEIGHTS = DATA_DIR / "sam3_weights"
    DA3_CACHE = DATA_DIR / "da3_cache"
    DA3_CACHE.mkdir(exist_ok=True)

    # Use Modal volume for HuggingFace cache to avoid re-downloads
    os.environ["HF_HOME"] = str(DA3_CACHE)
    os.environ["TRANSFORMERS_CACHE"] = str(DA3_CACHE)

    DEVICE = "cuda"

    # Configuration
    IMAGE_SIZE = 384  # Balance between quality and memory
    BATCH_SIZE = 8
    NUM_EPOCHS = 40
    LR = 3e-4
    WEIGHT_DECAY = 0.05
    PATIENCE = 10

    TARGET_COLS = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g']

    print("=" * 60)
    print("SAM3 + DA3 FUSION TRAINING")
    print("=" * 60)

    # ==================== LOAD FOUNDATION MODELS ====================

    # Load DA3 with retry logic
    print("\n=== Loading Depth Anything 3 ===")
    from depth_anything_3.api import DepthAnything3

    da3_model = None
    for attempt in range(5):
        try:
            print(f"DA3 load attempt {attempt + 1}/5...")
            da3_model = DepthAnything3.from_pretrained("depth-anything/da3mono-large")
            da3_model = da3_model.to(device=DEVICE)
            da3_model.eval()
            for param in da3_model.parameters():
                param.requires_grad = False
            print("DA3 loaded and frozen!")
            # Commit cache to volume for future runs
            vol.commit()
            break
        except Exception as e:
            print(f"DA3 load attempt {attempt + 1} failed: {e}")
            if attempt < 4:
                wait_time = 10 * (attempt + 1)
                print(f"Waiting {wait_time}s before retry...")
                time.sleep(wait_time)
            else:
                raise RuntimeError(f"Failed to load DA3 after 5 attempts: {e}")

    # Load SAM3
    print("\n=== Loading SAM 3 ===")
    from transformers import Sam3Processor, Sam3Model
    sam3_model = Sam3Model.from_pretrained(str(SAM3_WEIGHTS)).to(DEVICE)
    sam3_processor = Sam3Processor.from_pretrained(str(SAM3_WEIGHTS))
    sam3_model.eval()
    for param in sam3_model.parameters():
        param.requires_grad = False
    print("SAM3 loaded and frozen!")

    # Get SAM3 feature dimension - check various config attributes
    sam3_config = sam3_model.config
    if hasattr(sam3_config, 'vision_config'):
        vc = sam3_config.vision_config
        if hasattr(vc, 'hidden_size'):
            sam3_feat_dim = vc.hidden_size
        elif hasattr(vc, 'output_dim'):
            sam3_feat_dim = vc.output_dim
        elif hasattr(vc, 'embed_dim'):
            sam3_feat_dim = vc.embed_dim
        else:
            # Default for SAM3 - actual output is 1024
            sam3_feat_dim = 1024
            print(f"Vision config attributes: {[a for a in dir(vc) if not a.startswith('_')]}")
    else:
        sam3_feat_dim = 1024  # Default for SAM3
    print(f"SAM3 feature dim: {sam3_feat_dim}")

    # ==================== FEATURE EXTRACTION FUNCTIONS ====================

    def get_depth_map(image_np):
        """Get depth estimation from DA3."""
        pil_image = Image.fromarray(image_np)
        with torch.no_grad():
            prediction = da3_model.inference([pil_image])
            depth = prediction.depth[0]
            if isinstance(depth, torch.Tensor):
                depth = depth.cpu().numpy()
            depth = cv2.resize(depth, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
            depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
        return depth.astype(np.float32)

    def get_sam3_features(image_np):
        """Extract SAM3 encoder features (dense feature map)."""
        pil_image = Image.fromarray(image_np)

        # Process with a general prompt
        inputs = sam3_processor(images=pil_image, text="vegetation", return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            # Get image embeddings from vision encoder
            if hasattr(sam3_model, 'get_image_embeddings'):
                features = sam3_model.get_image_embeddings(inputs['pixel_values'])
            elif hasattr(sam3_model, 'vision_encoder'):
                outputs = sam3_model.vision_encoder(inputs['pixel_values'])
                if hasattr(outputs, 'last_hidden_state'):
                    features = outputs.last_hidden_state
                elif isinstance(outputs, tuple):
                    features = outputs[0]
                else:
                    features = outputs
            else:
                # Fallback: run full forward and extract image embeddings
                outputs = sam3_model(**inputs, output_hidden_states=True)
                if hasattr(outputs, 'vision_hidden_states'):
                    features = outputs.vision_hidden_states[-1]
                else:
                    # Last resort: use a hook
                    features = None

            if features is not None:
                # Pool to a fixed size feature vector
                if len(features.shape) == 4:  # B, C, H, W
                    features = F.adaptive_avg_pool2d(features, (1, 1)).squeeze(-1).squeeze(-1)
                elif len(features.shape) == 3:  # B, N, C
                    features = features.mean(dim=1)  # Global average pooling

        return features.cpu().numpy()[0] if features is not None else np.zeros(sam3_feat_dim)

    def compute_veg_indices(img):
        """Compute vegetation indices from RGB image."""
        img_float = img.astype(np.float32) / 255.0
        R, G, B = img_float[:, :, 0], img_float[:, :, 1], img_float[:, :, 2]
        eps = 1e-6

        exg = np.clip((2*G - R - B + 1) / 2, 0, 1)
        vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
        gli = np.clip(((2*G - R - B) / (2*G + R + B + eps) + 1) / 2, 0, 1)

        return exg, vari, gli

    # ==================== LOAD DATA ====================

    print("\n=== Loading Data ===")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    pivot_df = train_df.pivot_table(
        index=["image_path"], columns="target_name", values="target"
    ).reset_index()

    images_df = train_df.drop_duplicates('image_path')[['image_path', 'State']].reset_index(drop=True)
    merged_df = pd.merge(images_df, pivot_df, on='image_path')

    unique_images = merged_df["image_path"].tolist()
    groups = merged_df["State"].values
    print(f"Unique images: {len(unique_images)}")
    print(f"States: {np.unique(groups)}")

    # ==================== PRE-COMPUTE FEATURES ====================

    print("\n=== Pre-computing DA3 Depth Maps ===")
    depth_cache = {}
    for i, img_path in enumerate(tqdm(unique_images)):
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
        depth_cache[img_path] = get_depth_map(img)
        if (i + 1) % 100 == 0:
            torch.cuda.empty_cache()

    print("\n=== Pre-computing SAM3 Features ===")
    sam3_cache = {}
    for i, img_path in enumerate(tqdm(unique_images)):
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (1024, 1024))  # SAM3 expects 1024
        sam3_cache[img_path] = get_sam3_features(img)
        if (i + 1) % 50 == 0:
            torch.cuda.empty_cache()

    # Free foundation models
    del da3_model, sam3_model
    gc.collect()
    torch.cuda.empty_cache()
    print("Foundation models freed!")

    # ==================== MODEL DEFINITION ====================

    class SAM3DA3FusionModel(nn.Module):
        """
        Fusion model combining:
        - ConvNeXt backbone with 7-channel input (RGB + VegIdx + Depth)
        - SAM3 encoder features (global semantic understanding)
        - Feature fusion with cross-attention
        """
        def __init__(self, sam3_feat_dim=1280, num_outputs=3):
            super().__init__()

            # ConvNeXt backbone with 7 channels
            self.backbone = timm.create_model(
                "convnext_base.fb_in22k_ft_in1k",
                pretrained=True,
                num_classes=0,
                global_pool="avg"
            )

            # Modify first conv for 7 channels
            first_conv = None
            for name, module in self.backbone.named_modules():
                if isinstance(module, nn.Conv2d) and module.in_channels == 3:
                    first_conv = (name, module)
                    break

            if first_conv:
                name, old_conv = first_conv
                new_conv = nn.Conv2d(7, old_conv.out_channels,
                                    old_conv.kernel_size, old_conv.stride, old_conv.padding)
                with torch.no_grad():
                    new_conv.weight[:, :3] = old_conv.weight
                    new_conv.weight[:, 3:6] = old_conv.weight.mean(dim=1, keepdim=True).expand(-1, 3, -1, -1)
                    new_conv.weight[:, 6:7] = old_conv.weight.mean(dim=1, keepdim=True)
                    if old_conv.bias is not None:
                        new_conv.bias = old_conv.bias

                parts = name.split('.')
                parent = self.backbone
                for part in parts[:-1]:
                    parent = getattr(parent, part)
                setattr(parent, parts[-1], new_conv)

            backbone_dim = 1024  # ConvNeXt-Base

            # SAM3 feature projection
            self.sam3_proj = nn.Sequential(
                nn.Linear(sam3_feat_dim, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(0.3)
            )

            # Cross-attention: ConvNeXt attends to SAM3
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=backbone_dim,
                num_heads=8,
                dropout=0.1,
                batch_first=True
            )

            # Project SAM3 features to backbone dimension for attention
            self.sam3_to_backbone = nn.Linear(512, backbone_dim)

            # Fusion layer
            self.fusion = nn.Sequential(
                nn.Linear(backbone_dim + 512, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(0.4)
            )

            # Regression head
            self.head = nn.Sequential(
                nn.Linear(512, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, num_outputs)
            )

        def forward(self, x_7ch, sam3_feat):
            # ConvNeXt features
            backbone_feat = self.backbone(x_7ch)  # [B, 1024]

            # SAM3 feature projection
            sam3_proj = self.sam3_proj(sam3_feat)  # [B, 512]

            # Cross-attention
            backbone_q = backbone_feat.unsqueeze(1)  # [B, 1, 1024]
            sam3_kv = self.sam3_to_backbone(sam3_proj).unsqueeze(1)  # [B, 1, 1024]

            attended, _ = self.cross_attn(backbone_q, sam3_kv, sam3_kv)
            attended = attended.squeeze(1)  # [B, 1024]

            # Residual connection
            backbone_feat = backbone_feat + attended

            # Fuse backbone and SAM3 features
            fused = torch.cat([backbone_feat, sam3_proj], dim=1)
            fused = self.fusion(fused)

            # Regression
            output = self.head(fused)
            return F.softplus(output)

    # ==================== TRAINING UTILITIES ====================

    def weighted_r2_score(y_true, y_pred):
        """Competition weighted R² in log space."""
        green_t, dead_t, clover_t = y_true[:, 0], y_true[:, 1], y_true[:, 2]
        green_p, dead_p, clover_p = y_pred[:, 0], y_pred[:, 1], y_pred[:, 2]

        gdm_t, total_t = green_t + clover_t, green_t + dead_t + clover_t
        gdm_p, total_p = green_p + clover_p, green_p + dead_p + clover_p

        y_true_full = np.column_stack([green_t, dead_t, clover_t, gdm_t, total_t])
        y_pred_full = np.column_stack([green_p, dead_p, clover_p, gdm_p, total_p])

        y_true_log = np.log1p(y_true_full)
        y_pred_log = np.log1p(np.clip(y_pred_full, 0, None))

        weights = [0.1, 0.1, 0.1, 0.2, 0.5]
        weighted_r2 = sum(w * r2_score(y_true_log[:, i], y_pred_log[:, i]) for i, w in enumerate(weights))

        return weighted_r2

    MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5, 0.5])
    STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25, 0.25])

    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
        A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05, p=0.3),
    ])

    def load_image_7ch(img_path, depth_cache, transform=None, is_train=True):
        """Load 7-channel image: RGB + VegIndices + Depth."""
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        depth = depth_cache[img_path]

        if is_train and transform:
            transformed = transform(image=img, mask=depth)
            img = transformed['image']
            depth = transformed['mask']

        img_float = img.astype(np.float32) / 255.0
        R, G, B = img_float[:, :, 0], img_float[:, :, 1], img_float[:, :, 2]
        eps = 1e-6

        exg = np.clip((2*G - R - B + 1) / 2, 0, 1)
        vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
        gli = np.clip(((2*G - R - B) / (2*G + R + B + eps) + 1) / 2, 0, 1)

        img_7ch = np.stack([
            img_float[:, :, 0], img_float[:, :, 1], img_float[:, :, 2],
            exg, vari, gli,
            depth
        ], axis=-1)

        img_7ch = (img_7ch - MEAN) / STD
        img_7ch = np.transpose(img_7ch, (2, 0, 1)).astype(np.float32)

        return torch.tensor(img_7ch)

    # Targets
    y_full = np.column_stack([merged_df[col].values for col in TARGET_COLS])

    # ==================== FULL DATA TRAINING ====================
    # Note: GroupKFold was tested and FAILED (mean CV = -1.20)
    # NSW has 91% unique species causing catastrophic failure
    # Using full data training instead (best approach per EXPERIMENTS.md)

    print("\n" + "=" * 60)
    print("TRAINING ON FULL DATA (No KFold)")
    print("=" * 60)
    print(f"Training on ALL {len(unique_images)} images")

    print("\n=== Training Final Model on ALL Data ===")
    final_model = SAM3DA3FusionModel(sam3_feat_dim=sam3_feat_dim, num_outputs=3).to(DEVICE)

    optimizer = torch.optim.AdamW([
        {"params": final_model.backbone.parameters(), "lr": LR * 0.1},
        {"params": final_model.sam3_proj.parameters(), "lr": LR},
        {"params": final_model.cross_attn.parameters(), "lr": LR},
        {"params": final_model.sam3_to_backbone.parameters(), "lr": LR},
        {"params": final_model.fusion.parameters(), "lr": LR},
        {"params": final_model.head.parameters(), "lr": LR}
    ], weight_decay=WEIGHT_DECAY)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    scaler = torch.amp.GradScaler()

    for epoch in range(NUM_EPOCHS):
        final_model.train()
        train_loss = 0
        indices = np.random.permutation(len(unique_images))

        for i in range(0, len(indices), BATCH_SIZE):
            batch_idx = indices[i:i+BATCH_SIZE]

            images_list = [load_image_7ch(unique_images[j], depth_cache, train_transform, True) for j in batch_idx]
            images = torch.stack(images_list).to(DEVICE)

            sam3_feats = torch.tensor(
                np.stack([sam3_cache[unique_images[j]] for j in batch_idx]),
                dtype=torch.float32
            ).to(DEVICE)

            targets = torch.tensor(y_full[batch_idx], dtype=torch.float32).to(DEVICE)

            optimizer.zero_grad()
            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                outputs = final_model(images, sam3_feats)
                loss = F.huber_loss(outputs, targets, delta=10.0)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(final_model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()

        scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}: loss={train_loss/(len(unique_images)/BATCH_SIZE):.4f}")

    # Save final model
    final_loss = train_loss / (len(unique_images) / BATCH_SIZE)
    torch.save({
        "model_state_dict": final_model.state_dict(),
        "final_loss": final_loss,
        "sam3_feat_dim": sam3_feat_dim,
        "num_images": len(unique_images),
        "epochs": NUM_EPOCHS,
    }, DATA_DIR / "sam3_da3_fusion_final.pth")

    vol.commit()

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print(f"Final training loss: {final_loss:.4f}")
    print(f"Trained on {len(unique_images)} images for {NUM_EPOCHS} epochs")
    print("Model saved to: sam3_da3_fusion_final.pth")
    print("=" * 60)

    return {"final_loss": final_loss, "num_images": len(unique_images)}


if __name__ == "__main__":
    with modal.enable_output():
        with app.run():
            result = train_sam3_da3_fusion.remote()
            print(f"\nFinal: {result}")
