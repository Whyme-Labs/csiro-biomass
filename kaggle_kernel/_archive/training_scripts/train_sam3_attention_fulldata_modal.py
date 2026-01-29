"""
SAM3 Spatial Attention - Full Data Training
============================================
Train the proven 0.62 LB architecture on ALL data (no validation split).
Train 5 models with different seeds for ensemble diversity.
"""
import modal

app = modal.App("train-biomass-sam3-attention-fulldata")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "git")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "accelerate", "timm", "opencv-python-headless", "pandas", "numpy<2",
        "tqdm", "scikit-learn", "albumentations", "safetensors"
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
def train_sam3_attention_fulldata():
    """
    Train SAM3 attention model on FULL data with multiple seeds.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import timm
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from tqdm import tqdm
    import albumentations as A
    import gc
    from PIL import Image

    DATA_DIR = Path("/data")
    SAM3_WEIGHTS = DATA_DIR / "sam3_weights"
    DEVICE = "cuda"
    IMAGE_SIZE = 384
    BATCH_SIZE = 8
    NUM_EPOCHS = 40  # Fixed epochs
    N_MODELS = 5  # 5 models with different seeds

    # Load SAM3
    print("Loading SAM 3 model...")
    from transformers import Sam3Processor, Sam3Model

    sam3_model = Sam3Model.from_pretrained(str(SAM3_WEIGHTS)).to(DEVICE)
    sam3_processor = Sam3Processor.from_pretrained(str(SAM3_WEIGHTS))
    sam3_model.eval()
    print("SAM 3 loaded!")

    # Concept prompts - same as 0.62 version
    CONCEPT_PROMPTS = {
        "grass": "green grass",
        "clover": "clover plant",
        "dead": "dead brown vegetation",
        "plant": "plant vegetation"
    }

    def get_sam3_masks(image_np):
        """Get SAM3 segmentation masks - HARD masks using .any()"""
        pil_image = Image.fromarray(image_np)
        masks_dict = {}

        for category, prompt in CONCEPT_PROMPTS.items():
            try:
                inputs = sam3_processor(images=pil_image, text=prompt, return_tensors="pt").to(DEVICE)

                with torch.no_grad():
                    outputs = sam3_model(**inputs)

                results = sam3_processor.post_process_instance_segmentation(
                    outputs,
                    threshold=0.3,
                    mask_threshold=0.5,
                    target_sizes=[(IMAGE_SIZE, IMAGE_SIZE)]
                )[0]

                if len(results["masks"]) > 0:
                    # HARD mask - binary OR of all instance masks
                    combined_mask = results["masks"].any(dim=0).float().cpu().numpy()
                else:
                    combined_mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)

                masks_dict[category] = combined_mask

            except Exception as e:
                print(f"Error with prompt '{prompt}': {e}")
                masks_dict[category] = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)

        return masks_dict

    # Load data
    print("\n=== Loading Data ===")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    pivot_df = train_df.pivot_table(
        index=["image_path"], columns="target_name", values="target"
    ).reset_index()

    images_df = train_df.drop_duplicates('image_path')[['image_path', 'State', 'Species']].reset_index(drop=True)
    merged_df = pd.merge(images_df, pivot_df, on='image_path')

    unique_images = merged_df["image_path"].tolist()
    print(f"Total training images: {len(unique_images)}")

    # Pre-compute SAM3 masks
    print("\n=== Pre-computing SAM3 Masks ===")
    masks_cache = {}

    for i, img_path in enumerate(tqdm(unique_images)):
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        masks = get_sam3_masks(img)

        # Stack masks: (4, H, W) for grass, clover, dead, plant
        stacked = np.stack([
            masks['grass'],
            masks['clover'],
            masks['dead'],
            masks['plant']
        ], axis=0).astype(np.float32)

        masks_cache[img_path] = stacked

        if (i + 1) % 100 == 0:
            torch.cuda.empty_cache()

    print(f"Cached masks for {len(masks_cache)} images")

    # Free SAM3 model
    del sam3_model, sam3_processor
    gc.collect()
    torch.cuda.empty_cache()

    # Model architecture - EXACTLY same as 0.62 version
    class SpatialAttentionModule(nn.Module):
        """Use SAM3 masks to create spatial attention for feature maps."""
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
        """ConvNeXt with SAM3 spatial attention - EXACTLY same as 0.62"""
        def __init__(self):
            super().__init__()
            self.backbone = timm.create_model(
                "convnext_base.fb_in22k_ft_in1k",
                pretrained=True,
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

    # Augmentations - same as 0.62
    MEAN = np.array([0.485, 0.456, 0.406])
    STD = np.array([0.229, 0.224, 0.225])

    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05, p=0.5),
    ])

    def load_image_and_masks(img_path, masks_cache, transform=None):
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        masks = masks_cache[img_path]

        if transform:
            masks_list = [masks[i] for i in range(masks.shape[0])]
            transformed = transform(image=img, masks=masks_list)
            img = transformed['image']
            masks = np.stack(transformed['masks'], axis=0)

        img = img.astype(np.float32) / 255.0
        img = (img - MEAN) / STD
        img = np.transpose(img, (2, 0, 1)).astype(np.float32)

        return torch.tensor(img), torch.tensor(masks)

    # Prepare targets
    y_full = np.column_stack([
        merged_df["Dry_Green_g"].values,
        merged_df["Dry_Dead_g"].values,
        merged_df["Dry_Clover_g"].values,
        merged_df["GDM_g"].values,
        merged_df["Dry_Total_g"].values
    ])

    # Train 5 models with different seeds
    print("\n" + "="*60)
    print("FULL DATA TRAINING - 5 MODELS WITH DIFFERENT SEEDS")
    print("="*60)

    all_indices = np.arange(len(unique_images))

    for model_idx in range(N_MODELS):
        seed = model_idx * 42
        print(f"\n{'='*60}")
        print(f"Training Model {model_idx+1}/{N_MODELS} (seed={seed})")
        print(f"{'='*60}")

        torch.manual_seed(seed)
        np.random.seed(seed)

        model = SAM3AttentionModel().to(DEVICE)

        # Same optimizer settings as 0.62
        optimizer = torch.optim.AdamW([
            {"params": model.backbone.parameters(), "lr": 1e-5},
            {"params": model.spatial_attention.parameters(), "lr": 1e-4},
            {"params": model.head.parameters(), "lr": 5e-4}
        ], weight_decay=0.05)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
        criterion = nn.HuberLoss()

        best_loss = float('inf')
        best_model_state = None

        for epoch in range(NUM_EPOCHS):
            model.train()
            train_loss = 0
            np.random.shuffle(all_indices)

            for i in range(0, len(all_indices), BATCH_SIZE):
                batch_idx = all_indices[i:i+BATCH_SIZE]

                images_list = []
                masks_list = []
                for j in batch_idx:
                    img, mask = load_image_and_masks(unique_images[j], masks_cache, train_transform)
                    images_list.append(img)
                    masks_list.append(mask)

                images = torch.stack(images_list).to(DEVICE)
                masks = torch.stack(masks_list).to(DEVICE)
                targets = torch.tensor(y_full[batch_idx], dtype=torch.float32).to(DEVICE)

                optimizer.zero_grad()
                outputs = model(images, masks)
                loss = criterion(outputs, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                train_loss += loss.item()

            scheduler.step()
            avg_loss = train_loss / (len(all_indices) / BATCH_SIZE)

            if (epoch + 1) % 5 == 0:
                print(f"  Epoch {epoch+1}/{NUM_EPOCHS}: Train Loss={avg_loss:.4f}")

            # Save best by training loss
            if avg_loss < best_loss:
                best_loss = avg_loss
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(f"\nModel {model_idx+1} Best Train Loss: {best_loss:.4f}")

        # Check learned mask weights
        with torch.no_grad():
            weights = F.softmax(model.spatial_attention.mask_weights, dim=0)
            print(f"  Learned mask weights: grass={weights[0]:.3f}, clover={weights[1]:.3f}, dead={weights[2]:.3f}, plant={weights[3]:.3f}")

        # Save model
        save_path = DATA_DIR / f"sam3_attention_fulldata_fold{model_idx}.pth"
        torch.save(best_model_state, save_path)
        print(f"  Saved to {save_path}")

        del model, optimizer, scheduler, best_model_state
        gc.collect()
        torch.cuda.empty_cache()

    vol.commit()

    print("\n" + "="*60)
    print("FULL DATA TRAINING COMPLETE")
    print("="*60)
    print(f"Trained {N_MODELS} models on ALL {len(unique_images)} images")
    print("Models saved as sam3_attention_fulldata_fold{0-4}.pth")
    print("\nNext: Upload weights and submit!")


@app.local_entrypoint()
def main():
    train_sam3_attention_fulldata.remote()
