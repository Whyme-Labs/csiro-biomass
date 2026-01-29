"""
CPT DINOv3 with DINO-Style Self-Supervised Learning
====================================================
CRITICAL DIFFERENCE from previous CPT (which FAILED):
- Previous: Supervised segmentation on VegAnn -> Task mismatch!
- This: Self-supervised DINO objective -> Matches DINOv3's original training!

Strategy:
1. Use DINO-style student-teacher SSL (multi-crop)
2. LoRA-only updates (low risk, prevents forgetting)
3. CSIRO-anchored data mixing (30-50% CSIRO per batch)
4. Use CSIRO train images + GrassClover unlabeled

Why this should work:
- DINO SSL matches DINOv3's original pretraining objective
- LoRA prevents catastrophic forgetting of pretrained features
- CSIRO anchoring ensures domain doesn't drift away from target
- Adapts to "pasture/quadrat" statistics without task mismatch
"""

import modal
import os

app = modal.App("cpt-dinov3-dino-ssl")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

hf_secret = modal.Secret.from_name("huggingface-secret")
# Kaggle secret not needed - GrassClover already downloaded to volume

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "git", "unzip")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "accelerate", "transformers>=4.56.0", "opencv-python-headless",
        "pandas", "numpy<2", "tqdm", "scikit-learn", "albumentations",
        "safetensors", "huggingface_hub", "peft>=0.7.0", "kaggle"
    )
)


def compute_md5(filepath):
    import hashlib
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def save_weights_verified(state_dict, save_path, vol):
    import torch
    import shutil
    from pathlib import Path

    save_path = Path(save_path)
    temp_path = save_path.with_suffix('.pth.tmp')

    print(f"  Saving weights to {save_path}...")
    torch.save(state_dict, temp_path)
    md5_hash = compute_md5(temp_path)
    print(f"    MD5: {md5_hash}")

    try:
        loaded = torch.load(temp_path, map_location="cpu", weights_only=True)
        if len(loaded) != len(state_dict):
            raise ValueError(f"Key count mismatch")
        del loaded
        print(f"    Verification passed!")
    except Exception as e:
        print(f"    VERIFICATION FAILED: {e}")
        if temp_path.exists():
            temp_path.unlink()
        raise

    if save_path.exists():
        save_path.unlink()
    shutil.move(str(temp_path), str(save_path))

    vol.commit()
    print(f"    Volume committed")

    return md5_hash


@app.function(
    image=image,
    gpu="A100",
    timeout=21600,  # 6 hours
    volumes={DATA_DIR: vol},
    secrets=[hf_secret]
)
def cpt_dinov3_dino_ssl():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader, ConcatDataset, WeightedRandomSampler
    from torch.cuda.amp import GradScaler, autocast
    import cv2
    import numpy as np
    from pathlib import Path
    from tqdm import tqdm
    from transformers import AutoModel, AutoConfig
    from peft import LoraConfig, get_peft_model
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    import gc
    import json
    import warnings
    import os
    import copy
    import math
    warnings.filterwarnings("ignore")

    # Login to HuggingFace
    from huggingface_hub import login
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)
        print("Logged in to HuggingFace")

    # =========================================
    # Configuration
    # =========================================
    CONFIG = {
        "seed": 42,
        # CPT Stage A: CSIRO-only anchoring
        "stage_a_epochs": 3,
        # CPT Stage B: Mixed data
        "stage_b_epochs": 10,
        "batch_size": 16,
        # DINO-style multi-crop
        "global_crop_size": 224,
        "local_crop_size": 96,
        "n_global_crops": 2,
        "n_local_crops": 6,
        # LoRA config (conservative)
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "lora_layers": 8,  # Last 8 blocks
        # DINO training
        "teacher_temp": 0.04,
        "student_temp": 0.1,
        "teacher_momentum": 0.996,
        "center_momentum": 0.9,
        # Optimizer
        "lora_lr": 1e-4,
        "layernorm_lr": 5e-5,
        "weight_decay": 0.04,
        "warmup_epochs": 2,
        # CSIRO anchoring
        "csiro_batch_ratio": 0.4,  # 40% CSIRO per batch
        # Model
        "model_name": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "out_dim": 65536,  # DINO projection head output
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])
    torch.cuda.manual_seed_all(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv3 CPT with DINO-Style SSL + LoRA")
    print("=" * 60)
    print("KEY DIFFERENCES from previous (failed) CPT:")
    print("  1. Self-supervised DINO objective (NOT segmentation)")
    print("  2. LoRA-only updates (NOT full backbone)")
    print("  3. CSIRO-anchored batches (40% CSIRO per batch)")
    print("=" * 60)

    # =========================================
    # Check for GrassClover (already on volume from domain analysis)
    # =========================================
    grassclover_dir = data_path / "grassclover"
    if grassclover_dir.exists() and (any(grassclover_dir.rglob("*.jpg")) or any(grassclover_dir.rglob("*.png"))):
        print(f"GrassClover found at {grassclover_dir}")
    else:
        print("GrassClover not found on volume - will use CSIRO only")
        print("To add GrassClover, run the domain analysis script first or manually upload")

    # =========================================
    # Datasets
    # =========================================
    class UnlabeledImageDataset(Dataset):
        """Dataset for unlabeled images (just loads images, no labels)."""
        def __init__(self, image_paths, transform=None, is_csiro=False):
            self.image_paths = image_paths
            self.transform = transform
            self.is_csiro = is_csiro

        def __len__(self):
            return len(self.image_paths)

        def __getitem__(self, idx):
            img_path = str(self.image_paths[idx])
            img = cv2.imread(img_path)
            if img is None:
                # Return a random other image if this one fails
                return self.__getitem__((idx + 1) % len(self))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            if self.transform:
                transformed = self.transform(image=img)
                img = transformed["image"]

            return img, self.is_csiro

    class DINOMultiCropTransform:
        """DINO-style multi-crop augmentation - REGRESSION FRIENDLY VERSION.

        Key changes from standard DINO:
        - NO blur (preserves texture signal for biomass)
        - Minimal color jitter (preserves chlorophyll/greenness signal)
        - Larger local crops (preserves detail)
        - Less aggressive crop scales
        """
        def __init__(self, global_size=224, local_size=160, n_global=2, n_local=4):
            self.n_global = n_global
            self.n_local = n_local

            # Global crops - preserve color/texture cues important for biomass
            self.global_transform = A.Compose([
                A.RandomResizedCrop(size=(global_size, global_size), scale=(0.5, 1.0)),  # Less aggressive
                A.HorizontalFlip(p=0.5),
                # Minimal color jitter - NO brightness/hue changes (preserve chlorophyll signal)
                A.ColorJitter(brightness=0.1, contrast=0.2, saturation=0.1, hue=0.0, p=0.5),
                # NO blur - preserves texture signal
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])

            # Local crops - larger size to preserve detail
            self.local_transform = A.Compose([
                A.RandomResizedCrop(size=(local_size, local_size), scale=(0.2, 0.5)),  # Less tiny
                A.HorizontalFlip(p=0.5),
                A.ColorJitter(brightness=0.1, contrast=0.2, saturation=0.1, hue=0.0, p=0.5),
                # NO blur
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])

        def __call__(self, image):
            crops = []
            # Global crops
            for _ in range(self.n_global):
                crops.append(self.global_transform(image=image)["image"])
            # Local crops
            for _ in range(self.n_local):
                crops.append(self.local_transform(image=image)["image"])
            return crops

    class MultiCropDataset(Dataset):
        """Dataset that returns multiple crops per image."""
        def __init__(self, image_paths, multi_crop_transform, is_csiro=False):
            self.image_paths = image_paths
            self.transform = multi_crop_transform
            self.is_csiro = is_csiro

        def __len__(self):
            return len(self.image_paths)

        def __getitem__(self, idx):
            img_path = str(self.image_paths[idx])
            img = cv2.imread(img_path)
            if img is None:
                return self.__getitem__((idx + 1) % len(self))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            crops = self.transform(img)
            return crops, int(self.is_csiro)

    # =========================================
    # DINO Head (projection + prototypes)
    # =========================================
    class DINOHead(nn.Module):
        """DINO projection head."""
        def __init__(self, in_dim, out_dim=65536, hidden_dim=2048, bottleneck_dim=256):
            super().__init__()
            self.mlp = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, bottleneck_dim),
            )
            self.last_layer = nn.Linear(bottleneck_dim, out_dim, bias=False)
            # No normalization on last layer weights (unlike in CLIP)

        def forward(self, x):
            x = self.mlp(x)
            x = F.normalize(x, dim=-1, p=2)
            x = self.last_layer(x)
            return x

    # =========================================
    # DINO Loss
    # =========================================
    class DINOLoss(nn.Module):
        """DINO self-distillation loss."""
        def __init__(self, out_dim, teacher_temp=0.04, student_temp=0.1,
                     center_momentum=0.9, n_global_crops=2):
            super().__init__()
            self.teacher_temp = teacher_temp
            self.student_temp = student_temp
            self.center_momentum = center_momentum
            self.n_global_crops = n_global_crops
            self.register_buffer("center", torch.zeros(1, out_dim))

        def forward(self, student_output, teacher_output):
            """
            student_output: list of [n_global + n_local] tensors
            teacher_output: list of [n_global] tensors (teacher only sees global crops)
            """
            student_out = torch.cat(student_output, dim=0)  # (n_crops * B, out_dim)
            teacher_out = torch.cat(teacher_output, dim=0)  # (n_global * B, out_dim)

            # Teacher outputs: apply centering and sharpening
            teacher_out = F.softmax((teacher_out - self.center) / self.teacher_temp, dim=-1)
            teacher_out = teacher_out.detach()

            # Student outputs: just temperature
            student_out = F.log_softmax(student_out / self.student_temp, dim=-1)

            # Cross-entropy loss: match student to teacher
            n_crops = len(student_output)
            batch_size = student_output[0].shape[0]

            total_loss = 0
            n_loss_terms = 0

            for t_idx in range(self.n_global_crops):
                for s_idx in range(n_crops):
                    if s_idx == t_idx:
                        # Skip same crop
                        continue
                    # Get matching samples
                    t_out = teacher_out[t_idx * batch_size: (t_idx + 1) * batch_size]
                    s_out = student_out[s_idx * batch_size: (s_idx + 1) * batch_size]
                    loss = -torch.sum(t_out * s_out, dim=-1).mean()
                    total_loss += loss
                    n_loss_terms += 1

            total_loss /= n_loss_terms

            # Update center
            with torch.no_grad():
                batch_center = torch.mean(torch.cat(teacher_output, dim=0), dim=0, keepdim=True)
                self.center = self.center * self.center_momentum + batch_center * (1 - self.center_momentum)

            return total_loss

    # =========================================
    # Model with LoRA
    # =========================================
    class DINOv3WithLoRA(nn.Module):
        """DINOv3 backbone with LoRA adapters."""
        def __init__(self, model_name, lora_r=8, lora_alpha=16, lora_dropout=0.05,
                     lora_layers=8, out_dim=65536):
            super().__init__()

            print(f"Loading DINOv3 from {model_name}...")
            self.backbone = AutoModel.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
            )
            embed_dim = self.backbone.config.hidden_size
            print(f"Embed dim: {embed_dim}")

            # Freeze everything first
            for param in self.backbone.parameters():
                param.requires_grad = False

            # Apply LoRA to attention modules
            # DINOv3 HuggingFace model uses: q_proj, k_proj, v_proj, o_proj
            print(f"Applying LoRA to attention modules (q_proj, k_proj, v_proj, o_proj)...")

            lora_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                lora_dropout=lora_dropout,
                bias="none",
            )

            self.backbone = get_peft_model(self.backbone, lora_config)
            self.backbone.print_trainable_parameters()

            # Enable LayerNorm training manually
            for name, param in self.backbone.named_parameters():
                if "norm" in name.lower() or "layernorm" in name.lower():
                    param.requires_grad = True

            # Projection head for DINO
            self.head = DINOHead(embed_dim, out_dim=out_dim)

        def forward(self, x):
            # Get CLS token
            outputs = self.backbone(x)
            cls_token = outputs.last_hidden_state[:, 0]
            # Project
            return self.head(cls_token)

    # =========================================
    # Collect image paths
    # =========================================
    print("\n=== Collecting image paths ===")

    # CSIRO train images
    import pandas as pd
    train_df = pd.read_csv(data_path / "train.csv")
    csiro_paths = []
    for img_path in train_df["image_path"].unique():
        full_path = data_path / img_path
        if full_path.exists():
            csiro_paths.append(full_path)
    print(f"CSIRO images: {len(csiro_paths)}")

    # GrassClover images (just use the RGB images, ignore masks)
    grassclover_paths = []
    if grassclover_dir.exists():
        # GrassClover structure: images are in subdirectories
        for ext in ["*.jpg", "*.png", "*.jpeg"]:
            grassclover_paths.extend(list(grassclover_dir.rglob(ext)))
        # Filter out mask files (usually have 'mask' or 'label' in name)
        grassclover_paths = [p for p in grassclover_paths
                            if 'mask' not in p.name.lower() and 'label' not in p.name.lower()]
    print(f"GrassClover images: {len(grassclover_paths)}")

    if len(grassclover_paths) == 0:
        print("WARNING: No GrassClover images found. Using CSIRO only.")

    # =========================================
    # Create datasets
    # =========================================
    multi_crop = DINOMultiCropTransform(
        global_size=CONFIG["global_crop_size"],
        local_size=CONFIG["local_crop_size"],
        n_global=CONFIG["n_global_crops"],
        n_local=CONFIG["n_local_crops"]
    )

    csiro_dataset = MultiCropDataset(csiro_paths, multi_crop, is_csiro=True)
    print(f"CSIRO dataset size: {len(csiro_dataset)}")

    if len(grassclover_paths) > 0:
        grassclover_dataset = MultiCropDataset(grassclover_paths, multi_crop, is_csiro=False)
        print(f"GrassClover dataset size: {len(grassclover_dataset)}")
    else:
        grassclover_dataset = None

    # =========================================
    # Create models (student and teacher)
    # =========================================
    print("\n=== Creating models ===")
    student = DINOv3WithLoRA(
        CONFIG["model_name"],
        lora_r=CONFIG["lora_r"],
        lora_alpha=CONFIG["lora_alpha"],
        lora_dropout=CONFIG["lora_dropout"],
        lora_layers=CONFIG["lora_layers"],
        out_dim=CONFIG["out_dim"]
    ).to(device)

    # Teacher is EMA of student (with projection head)
    teacher = DINOv3WithLoRA(
        CONFIG["model_name"],
        lora_r=CONFIG["lora_r"],
        lora_alpha=CONFIG["lora_alpha"],
        lora_dropout=0.0,  # No dropout in teacher
        lora_layers=CONFIG["lora_layers"],
        out_dim=CONFIG["out_dim"]
    ).to(device)

    # Initialize teacher from student
    teacher.load_state_dict(student.state_dict())
    for param in teacher.parameters():
        param.requires_grad = False

    # =========================================
    # Loss and optimizer
    # =========================================
    dino_loss = DINOLoss(
        out_dim=CONFIG["out_dim"],
        teacher_temp=CONFIG["teacher_temp"],
        student_temp=CONFIG["student_temp"],
        center_momentum=CONFIG["center_momentum"],
        n_global_crops=CONFIG["n_global_crops"]
    ).to(device)

    # Separate param groups for LoRA, LayerNorm (backbone), and Head
    # Use param id to avoid duplicates
    head_param_ids = {id(p) for p in student.head.parameters()}

    lora_params = []
    ln_params = []
    head_params = []

    for name, param in student.named_parameters():
        if not param.requires_grad:
            continue

        if id(param) in head_param_ids:
            head_params.append(param)
        elif "lora" in name.lower():
            lora_params.append(param)
        else:
            ln_params.append(param)

    optimizer = torch.optim.AdamW([
        {"params": lora_params, "lr": CONFIG["lora_lr"]},
        {"params": ln_params, "lr": CONFIG["layernorm_lr"]},
        {"params": head_params, "lr": CONFIG["lora_lr"]},
    ], weight_decay=CONFIG["weight_decay"])

    print(f"LoRA params: {sum(p.numel() for p in lora_params)}")
    print(f"LayerNorm params: {sum(p.numel() for p in ln_params)}")
    print(f"Head params: {sum(p.numel() for p in head_params)}")

    scaler = GradScaler()

    # =========================================
    # Collate function for multi-crop
    # =========================================
    def multicrop_collate(batch):
        """Collate multi-crop batches."""
        n_crops = len(batch[0][0])
        crops = [[] for _ in range(n_crops)]
        is_csiro = []

        for crops_list, csiro_flag in batch:
            for i, crop in enumerate(crops_list):
                crops[i].append(crop)
            is_csiro.append(csiro_flag)

        crops = [torch.stack(c, dim=0) for c in crops]
        is_csiro = torch.tensor(is_csiro)
        return crops, is_csiro

    # =========================================
    # EMA update for teacher
    # =========================================
    @torch.no_grad()
    def update_teacher(student, teacher, momentum):
        for param_s, param_t in zip(student.parameters(), teacher.parameters()):
            param_t.data = momentum * param_t.data + (1 - momentum) * param_s.data

    # =========================================
    # Training function
    # =========================================
    def train_epoch(dataloader, epoch, total_epochs, stage_name):
        student.train()
        teacher.eval()

        total_loss = 0
        n_batches = 0
        csiro_count = 0
        other_count = 0

        pbar = tqdm(dataloader, desc=f"{stage_name} Epoch {epoch+1}/{total_epochs}")
        for crops, is_csiro in pbar:
            # Move crops to device
            crops = [c.to(device) for c in crops]

            optimizer.zero_grad()

            with autocast():
                # Student: process all crops
                student_outputs = []
                for crop in crops:
                    student_outputs.append(student(crop))

                # Teacher: only global crops (first n_global)
                with torch.no_grad():
                    teacher_outputs = []
                    for crop in crops[:CONFIG["n_global_crops"]]:
                        teacher_outputs.append(teacher(crop))

                loss = dino_loss(student_outputs, teacher_outputs)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # Update teacher EMA
            with torch.no_grad():
                # Cosine schedule for momentum
                progress = (epoch * len(dataloader) + n_batches) / (total_epochs * len(dataloader))
                momentum = CONFIG["teacher_momentum"] + (1 - CONFIG["teacher_momentum"]) * (1 - math.cos(math.pi * progress)) / 2
                update_teacher(student, teacher, momentum)

            total_loss += loss.item()
            n_batches += 1
            csiro_count += is_csiro.sum().item()
            other_count += (1 - is_csiro).sum().item()

            pbar.set_postfix({
                "loss": f"{total_loss/n_batches:.4f}",
                "csiro%": f"{100*csiro_count/(csiro_count+other_count+1e-8):.1f}%"
            })

        return total_loss / n_batches

    # =========================================
    # Stage A: CSIRO-only anchoring
    # =========================================
    print("\n" + "=" * 60)
    print("STAGE A: CSIRO-only anchoring")
    print("=" * 60)

    csiro_loader = DataLoader(
        csiro_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        num_workers=4,
        collate_fn=multicrop_collate,
        drop_last=True
    )

    for epoch in range(CONFIG["stage_a_epochs"]):
        loss = train_epoch(csiro_loader, epoch, CONFIG["stage_a_epochs"], "Stage A")
        print(f"Stage A Epoch {epoch+1}: Loss = {loss:.4f}")

    # =========================================
    # Stage B: Mixed CSIRO + GrassClover
    # =========================================
    if grassclover_dataset is not None:
        print("\n" + "=" * 60)
        print("STAGE B: Mixed CSIRO + GrassClover")
        print("=" * 60)

        # Create weighted sampler to ensure CSIRO ratio
        combined_dataset = ConcatDataset([csiro_dataset, grassclover_dataset])

        # Weights: higher for CSIRO to achieve target ratio
        n_csiro = len(csiro_dataset)
        n_gc = len(grassclover_dataset)
        target_csiro_ratio = CONFIG["csiro_batch_ratio"]

        # w_csiro * n_csiro / (w_csiro * n_csiro + w_gc * n_gc) = target_ratio
        # Solve: w_csiro / w_gc = target_ratio * n_gc / ((1 - target_ratio) * n_csiro)
        w_csiro = target_csiro_ratio * n_gc
        w_gc = (1 - target_csiro_ratio) * n_csiro
        # Normalize
        w_csiro = w_csiro / (w_csiro + w_gc)
        w_gc = w_gc / (w_csiro + w_gc)

        weights = [w_csiro] * n_csiro + [w_gc] * n_gc
        sampler = WeightedRandomSampler(weights, num_samples=len(combined_dataset), replacement=True)

        mixed_loader = DataLoader(
            combined_dataset,
            batch_size=CONFIG["batch_size"],
            sampler=sampler,
            num_workers=4,
            collate_fn=multicrop_collate,
            drop_last=True
        )

        for epoch in range(CONFIG["stage_b_epochs"]):
            loss = train_epoch(mixed_loader, epoch, CONFIG["stage_b_epochs"], "Stage B")
            print(f"Stage B Epoch {epoch+1}: Loss = {loss:.4f}")
    else:
        print("\nSkipping Stage B (no GrassClover data)")
        # Continue with CSIRO only for more epochs
        for epoch in range(CONFIG["stage_b_epochs"]):
            loss = train_epoch(csiro_loader, epoch, CONFIG["stage_b_epochs"], "CSIRO-only")
            print(f"Extended CSIRO Epoch {epoch+1}: Loss = {loss:.4f}")

    # =========================================
    # Save CPT'd backbone using PEFT's native save
    # =========================================
    print("\n=== Saving CPT'd model ===")
    output_dir = data_path / "dinov3_cpt_dino_ssl_v2"
    output_dir.mkdir(exist_ok=True)

    # Use PEFT's native save to avoid missing keys
    peft_save_dir = output_dir / "peft_adapter"
    student.backbone.save_pretrained(str(peft_save_dir))
    print(f"Saved PEFT adapter to {peft_save_dir}")

    # Also save LayerNorm weights separately (PEFT doesn't save these)
    # Use "norm" pattern to catch norm1, norm2, etc.
    ln_state = {k: v.cpu() for k, v in student.backbone.state_dict().items()
                if "norm" in k.lower() and "lora" not in k.lower()}
    print(f"LayerNorm keys to save: {len(ln_state)}")

    # Save head and other state
    cpt_state = {
        "layernorm_weights": ln_state,
        "head": {k: v.cpu() for k, v in student.head.state_dict().items()},
        "config": CONFIG,
        "center": dino_loss.center.cpu(),
    }

    save_path = output_dir / "cpt_extras.pth"
    md5 = save_weights_verified(cpt_state, save_path, vol)

    print(f"\nCPT complete!")
    print(f"PEFT adapter: {peft_save_dir}")
    print(f"Extras (LN, head): {save_path}")
    print(f"MD5: {md5}")

    # Save config
    config_path = output_dir / "config.json"
    with open(config_path, "w") as f:
        json.dump(CONFIG, f, indent=2)
    vol.commit()

    return {
        "status": "success",
        "peft_adapter_dir": str(peft_save_dir),
        "extras_path": str(save_path),
        "md5": md5,
        "stage_a_epochs": CONFIG["stage_a_epochs"],
        "stage_b_epochs": CONFIG["stage_b_epochs"],
    }


@app.local_entrypoint()
def main():
    result = cpt_dinov3_dino_ssl.remote()
    print(f"\nResult: {result}")
