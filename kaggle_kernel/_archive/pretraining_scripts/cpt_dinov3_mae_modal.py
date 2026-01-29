"""
CPT DINOv3 with MAE (Masked Autoencoder) Objective
===================================================
KEY DIFFERENCE from DINO CPT (which failed):
- DINO: Contrastive, learns view invariance → destroys biomass cues
- MAE: Reconstruction, preserves texture/color/scale → keeps biomass cues

Strategy:
1. Mask 75% of patches randomly
2. Encode visible patches with DINOv3 + LoRA
3. Lightweight decoder reconstructs masked patches
4. Loss = MSE on masked patches only

Why this should work:
- Reconstruction objective preserves ALL visual information
- No view-invariance objective (unlike DINO)
- Learns fine-grained texture/color features needed for biomass
- Minimal augmentation (masking itself is the only transform)
"""

import modal
import os

app = modal.App("cpt-dinov3-mae")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

hf_secret = modal.Secret.from_name("huggingface-secret")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "git")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "accelerate", "transformers>=4.56.0", "opencv-python-headless",
        "pandas", "numpy<2", "tqdm", "scikit-learn", "albumentations",
        "safetensors", "huggingface_hub", "peft>=0.7.0"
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
def cpt_dinov3_mae():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader, ConcatDataset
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
        "epochs": 15,
        "batch_size": 16,
        "img_size": 224,
        "patch_size": 16,  # DINOv3-ViT-L16 uses 16x16 patches (the "16" in name)
        "mask_ratio": 0.75,  # Mask 75% of patches (standard MAE)
        # LoRA config
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        # Decoder config (lightweight)
        "decoder_embed_dim": 256,
        "decoder_depth": 4,
        "decoder_num_heads": 8,
        # Optimizer
        "encoder_lr": 1e-4,  # LoRA + LayerNorm
        "decoder_lr": 1e-3,  # Decoder (discarded after CPT)
        "weight_decay": 0.05,
        "warmup_epochs": 2,
        # Model
        "model_name": "facebook/dinov3-vitl16-pretrain-lvd1689m",
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])
    torch.cuda.manual_seed_all(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv3 CPT with MAE (Masked Autoencoder)")
    print("=" * 60)
    print("KEY DIFFERENCE from DINO CPT:")
    print("  - DINO: Contrastive → destroys color/texture")
    print("  - MAE: Reconstruction → preserves everything")
    print("=" * 60)
    print(f"Mask ratio: {CONFIG['mask_ratio']*100:.0f}%")
    print(f"Image size: {CONFIG['img_size']}")
    print(f"Patch size: {CONFIG['patch_size']}")
    print("=" * 60)

    # =========================================
    # Dataset - Simple, minimal augmentation
    # =========================================
    class MAEDataset(Dataset):
        """Dataset for MAE - minimal augmentation, just normalization."""
        def __init__(self, image_paths, img_size=224):
            self.image_paths = image_paths
            self.img_size = img_size

            # Minimal augmentation - preserve visual information!
            self.transform = A.Compose([
                A.Resize(img_size, img_size),
                A.HorizontalFlip(p=0.5),  # Only geometric, preserves color
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])

        def __len__(self):
            return len(self.image_paths)

        def __getitem__(self, idx):
            img_path = str(self.image_paths[idx])
            img = cv2.imread(img_path)
            if img is None:
                return self.__getitem__((idx + 1) % len(self))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            transformed = self.transform(image=img)
            return transformed["image"]

    # =========================================
    # MAE Decoder (lightweight, discarded after CPT)
    # =========================================
    class MAEDecoder(nn.Module):
        """Lightweight decoder for MAE reconstruction."""
        def __init__(self, encoder_embed_dim=1024, decoder_embed_dim=256,
                     decoder_depth=4, decoder_num_heads=8, patch_size=14, img_size=224):
            super().__init__()

            self.patch_size = patch_size
            self.num_patches = (img_size // patch_size) ** 2

            # Project encoder features to decoder dimension
            self.decoder_embed = nn.Linear(encoder_embed_dim, decoder_embed_dim)

            # Mask token (learnable)
            self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
            nn.init.normal_(self.mask_token, std=0.02)

            # Positional embedding for decoder
            self.decoder_pos_embed = nn.Parameter(
                torch.zeros(1, self.num_patches, decoder_embed_dim)
            )
            nn.init.normal_(self.decoder_pos_embed, std=0.02)

            # Transformer decoder blocks
            decoder_layer = nn.TransformerEncoderLayer(
                d_model=decoder_embed_dim,
                nhead=decoder_num_heads,
                dim_feedforward=decoder_embed_dim * 4,
                dropout=0.1,
                activation='gelu',
                batch_first=True,
                norm_first=True
            )
            self.decoder_blocks = nn.TransformerEncoder(decoder_layer, num_layers=decoder_depth)

            # Output projection to pixel values
            self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size * patch_size * 3)

            # Norm
            self.decoder_norm = nn.LayerNorm(decoder_embed_dim)

        def forward(self, x, ids_restore):
            """
            x: (B, num_visible, encoder_embed_dim) - encoded visible patches
            ids_restore: (B, num_patches) - indices to restore original order
            """
            batch_size = x.shape[0]

            # Project to decoder dimension
            x = self.decoder_embed(x)

            # Append mask tokens
            num_mask = self.num_patches - x.shape[1]
            mask_tokens = self.mask_token.expand(batch_size, num_mask, -1)
            x = torch.cat([x, mask_tokens], dim=1)

            # Unshuffle to restore original patch order
            x = torch.gather(x, dim=1, index=ids_restore.unsqueeze(-1).expand(-1, -1, x.shape[-1]))

            # Add positional embedding
            x = x + self.decoder_pos_embed

            # Decode
            x = self.decoder_blocks(x)
            x = self.decoder_norm(x)

            # Predict pixels
            x = self.decoder_pred(x)  # (B, num_patches, patch_size^2 * 3)

            return x

    # =========================================
    # MAE Model with LoRA encoder
    # =========================================
    class MAEWithLoRA(nn.Module):
        """MAE with DINOv3 encoder + LoRA."""
        def __init__(self, model_name, lora_r=8, lora_alpha=16, lora_dropout=0.05,
                     decoder_embed_dim=256, decoder_depth=4, decoder_num_heads=8,
                     patch_size=14, img_size=224, mask_ratio=0.75):
            super().__init__()

            self.mask_ratio = mask_ratio
            self.patch_size = patch_size
            self.img_size = img_size
            self.num_patches = (img_size // patch_size) ** 2

            print(f"Loading DINOv3 from {model_name}...")
            self.encoder = AutoModel.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
            )
            self.encoder_embed_dim = self.encoder.config.hidden_size
            print(f"Encoder embed dim: {self.encoder_embed_dim}")

            # Freeze encoder, then apply LoRA
            for param in self.encoder.parameters():
                param.requires_grad = False

            # Apply LoRA
            lora_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                lora_dropout=lora_dropout,
                bias="none",
            )
            self.encoder = get_peft_model(self.encoder, lora_config)
            self.encoder.print_trainable_parameters()

            # Enable LayerNorm training
            for name, param in self.encoder.named_parameters():
                if "norm" in name.lower():
                    param.requires_grad = True

            # Decoder
            self.decoder = MAEDecoder(
                encoder_embed_dim=self.encoder_embed_dim,
                decoder_embed_dim=decoder_embed_dim,
                decoder_depth=decoder_depth,
                decoder_num_heads=decoder_num_heads,
                patch_size=patch_size,
                img_size=img_size
            )

        def patchify(self, imgs):
            """Convert images to patches."""
            B, C, H, W = imgs.shape
            p = self.patch_size
            h, w = H // p, W // p

            x = imgs.reshape(B, C, h, p, w, p)
            x = x.permute(0, 2, 4, 3, 5, 1)  # (B, h, w, p, p, C)
            x = x.reshape(B, h * w, p * p * C)  # (B, num_patches, patch_size^2 * 3)
            return x

        def random_masking(self, x, mask_ratio):
            """
            Random masking for patches.
            x: (B, N, D) - patch embeddings
            Returns: masked x, mask, ids_restore
            """
            B, N, D = x.shape
            num_keep = int(N * (1 - mask_ratio))

            # Random noise for shuffling
            noise = torch.rand(B, N, device=x.device)

            # Sort noise to get shuffled indices
            ids_shuffle = torch.argsort(noise, dim=1)
            ids_restore = torch.argsort(ids_shuffle, dim=1)

            # Keep first num_keep patches
            ids_keep = ids_shuffle[:, :num_keep]
            x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))

            # Binary mask: 0 = keep, 1 = remove
            mask = torch.ones(B, N, device=x.device)
            mask[:, :num_keep] = 0
            mask = torch.gather(mask, dim=1, index=ids_restore)

            return x_masked, mask, ids_restore, ids_keep

        def forward_encoder(self, x, ids_keep):
            """Encode only visible patches."""
            # Get patch embeddings from DINOv3
            # DINOv3 returns: last_hidden_state with [CLS, registers, patches]
            outputs = self.encoder(x)
            hidden = outputs.last_hidden_state

            # Remove CLS and register tokens, keep only patch tokens
            # DINOv3 has 4 register tokens
            num_register = 4
            patch_tokens = hidden[:, 1 + num_register:]  # (B, num_patches, D)

            # Select only visible patches
            B, N, D = patch_tokens.shape
            visible_patches = torch.gather(
                patch_tokens, dim=1,
                index=ids_keep.unsqueeze(-1).expand(-1, -1, D)
            )

            return visible_patches

        def forward(self, imgs):
            """
            MAE forward pass.
            imgs: (B, 3, H, W)
            Returns: loss, pred, mask
            """
            # Patchify for target
            target = self.patchify(imgs)  # (B, num_patches, patch_size^2 * 3)

            # Get full patch embeddings first (we need them for masking)
            with torch.no_grad():
                outputs = self.encoder(imgs)
                hidden = outputs.last_hidden_state
                num_register = 4
                full_patches = hidden[:, 1 + num_register:]

            # Random masking
            _, mask, ids_restore, ids_keep = self.random_masking(
                full_patches, self.mask_ratio
            )

            # Encode visible patches (with gradients this time)
            visible = self.forward_encoder(imgs, ids_keep)

            # Decode
            pred = self.decoder(visible, ids_restore)  # (B, num_patches, patch_size^2 * 3)

            # Loss: MSE on masked patches only
            loss = (pred - target) ** 2
            loss = loss.mean(dim=-1)  # Mean over patch pixels
            loss = (loss * mask).sum() / mask.sum()  # Mean over masked patches

            return loss, pred, mask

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

    # GrassClover images
    grassclover_dir = data_path / "grassclover"
    grassclover_paths = []
    if grassclover_dir.exists():
        for ext in ["*.jpg", "*.png", "*.jpeg"]:
            grassclover_paths.extend(list(grassclover_dir.rglob(ext)))
        grassclover_paths = [p for p in grassclover_paths
                            if 'mask' not in p.name.lower() and 'label' not in p.name.lower()]
    print(f"GrassClover images: {len(grassclover_paths)}")

    # Combine datasets
    all_paths = csiro_paths + grassclover_paths
    print(f"Total images: {len(all_paths)}")

    # =========================================
    # Create dataset and dataloader
    # =========================================
    dataset = MAEDataset(all_paths, img_size=CONFIG["img_size"])
    dataloader = DataLoader(
        dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        num_workers=4,
        drop_last=True
    )
    print(f"Batches per epoch: {len(dataloader)}")

    # =========================================
    # Create model
    # =========================================
    print("\n=== Creating MAE model ===")
    model = MAEWithLoRA(
        CONFIG["model_name"],
        lora_r=CONFIG["lora_r"],
        lora_alpha=CONFIG["lora_alpha"],
        lora_dropout=CONFIG["lora_dropout"],
        decoder_embed_dim=CONFIG["decoder_embed_dim"],
        decoder_depth=CONFIG["decoder_depth"],
        decoder_num_heads=CONFIG["decoder_num_heads"],
        patch_size=CONFIG["patch_size"],
        img_size=CONFIG["img_size"],
        mask_ratio=CONFIG["mask_ratio"]
    ).to(device)

    # =========================================
    # Optimizer - separate LRs
    # =========================================
    encoder_params = []
    decoder_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "decoder" in name:
            decoder_params.append(param)
        else:
            encoder_params.append(param)

    print(f"Encoder trainable params: {sum(p.numel() for p in encoder_params):,}")
    print(f"Decoder params: {sum(p.numel() for p in decoder_params):,}")

    optimizer = torch.optim.AdamW([
        {"params": encoder_params, "lr": CONFIG["encoder_lr"]},
        {"params": decoder_params, "lr": CONFIG["decoder_lr"]},
    ], weight_decay=CONFIG["weight_decay"])

    scaler = GradScaler()

    # =========================================
    # Training loop
    # =========================================
    print("\n=== Starting MAE training ===")
    best_loss = float('inf')

    for epoch in range(CONFIG["epochs"]):
        model.train()
        total_loss = 0
        n_batches = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{CONFIG['epochs']}")
        for imgs in pbar:
            imgs = imgs.to(device)

            optimizer.zero_grad()

            with autocast():
                loss, pred, mask = model(imgs)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            n_batches += 1

            pbar.set_postfix({"loss": f"{total_loss/n_batches:.4f}"})

        avg_loss = total_loss / n_batches
        print(f"Epoch {epoch+1}: Loss = {avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            print(f"  New best loss!")

    # =========================================
    # Save encoder LoRA + LayerNorm (discard decoder)
    # =========================================
    print("\n=== Saving CPT'd encoder (discarding decoder) ===")
    output_dir = data_path / "dinov3_cpt_mae"
    output_dir.mkdir(exist_ok=True)

    # Use PEFT's native save for LoRA adapter
    peft_save_dir = output_dir / "peft_adapter"
    model.encoder.save_pretrained(str(peft_save_dir))
    print(f"Saved PEFT adapter to {peft_save_dir}")

    # Save LayerNorm weights separately
    ln_state = {k: v.cpu() for k, v in model.encoder.state_dict().items()
                if "norm" in k.lower() and "lora" not in k.lower()}
    print(f"LayerNorm keys to save: {len(ln_state)}")

    # Save extras
    cpt_state = {
        "layernorm_weights": ln_state,
        "config": CONFIG,
        "final_loss": best_loss,
    }

    save_path = output_dir / "cpt_extras.pth"
    md5 = save_weights_verified(cpt_state, save_path, vol)

    # Save config
    config_path = output_dir / "config.json"
    with open(config_path, "w") as f:
        json.dump(CONFIG, f, indent=2)
    vol.commit()

    print(f"\nMAE CPT complete!")
    print(f"PEFT adapter: {peft_save_dir}")
    print(f"Extras (LN): {save_path}")
    print(f"Final loss: {best_loss:.4f}")
    print(f"MD5: {md5}")

    return {
        "status": "success",
        "peft_adapter_dir": str(peft_save_dir),
        "extras_path": str(save_path),
        "md5": md5,
        "epochs": CONFIG["epochs"],
        "final_loss": best_loss,
    }


@app.local_entrypoint()
def main():
    result = cpt_dinov3_mae.remote()
    print(f"\nResult: {result}")
