"""
Generate OOF predictions from DINOv3 V5 5-fold models.
These will be used as soft targets for knowledge distillation.
"""

import modal

vol = modal.Volume.from_name("biomass-data")
app = modal.App("generate-oof-predictions")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1-mesa-glx", "libglib2.0-0")
    .pip_install(
        "torch>=2.0.0",
        "torchvision",
        "numpy",
        "pandas",
        "scikit-learn",
        "opencv-python-headless",
        "tqdm",
        "transformers>=4.56.0",  # Must be 4.56+ for DINOv3 support
        "safetensors",
        "huggingface_hub",
    )
)

DATA_DIR = "/data"
WEIGHTS_DIR = "/weights"


@app.function(
    image=image,
    gpu="A100",
    timeout=3600,
    volumes={DATA_DIR: vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def generate_oof():
    import os
    import json
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import numpy as np
    import pandas as pd
    import cv2
    from pathlib import Path
    from sklearn.model_selection import KFold
    from tqdm import tqdm

    # Weights are already on Modal volume
    weights_dir = Path(DATA_DIR)

    # Use HuggingFace model directly - transformers 4.56+ has DINOv3 support
    dinov3_model_name = "facebook/dinov3-vitl16-pretrain-lvd1689m"
    print(f"Using DINOv3 model: {dinov3_model_name}")

    device = torch.device("cuda")

    # Config - must match training exactly
    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "img_size": 576,
        "n_targets": 3,
        "hidden_dim": 512,
        "proj_dim": 256,
        "dropout": 0.1,
        "num_register_tokens": 4,
        "num_query_tokens": 4,
        "num_attn_heads": 4,
        "attn_dropout": 0.1,
        "gate_temp": 1.0,
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    # Model definition - same as training
    class DINOv3NativeHeadFineTuned(nn.Module):
        def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                     dropout=0.1, num_register_tokens=4, num_query_tokens=4,
                     num_attn_heads=4, attn_dropout=0.1, gate_temp=1.0):
            super().__init__()

            from transformers import AutoModel
            self.backbone = AutoModel.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
                output_hidden_states=True,
            )
            self.embed_dim = self.backbone.config.hidden_size
            self.n_targets = n_targets
            self.num_register_tokens = num_register_tokens
            self.gate_temp = gate_temp

            self.proj = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

            self.patch_gate = nn.Sequential(
                nn.Linear(proj_dim, proj_dim // 4),
                nn.GELU(),
                nn.Linear(proj_dim // 4, 1),
            )

            self.query_tokens = nn.Parameter(torch.randn(1, num_query_tokens, proj_dim) * 0.02)
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=proj_dim,
                num_heads=num_attn_heads,
                dropout=attn_dropout,
                batch_first=True
            )
            self.cross_attn_norm = nn.LayerNorm(proj_dim)

            pooled_dim = proj_dim * 4

            self.mean_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )

            self.logvar_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )

        def _extract_features(self, pixel_values):
            outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
            hidden = outputs.last_hidden_state
            B = hidden.shape[0]
            R = self.num_register_tokens

            cls_token = hidden[:, 0]
            reg_tokens = hidden[:, 1:1+R]
            patch_tokens = hidden[:, 1+R:]

            cls_proj = self.proj(cls_token)
            reg_proj = self.proj(reg_tokens)
            patch_proj = self.proj(patch_tokens)

            reg_mean = reg_proj.mean(dim=1)

            gate_logits = self.patch_gate(patch_proj)
            gate_weights = F.softmax(gate_logits / self.gate_temp, dim=1)
            patch_attn = (gate_weights * patch_proj).sum(dim=1)

            kv_tokens = torch.cat([reg_proj, patch_proj], dim=1)
            queries = self.query_tokens.expand(B, -1, -1)
            attn_out, _ = self.cross_attn(queries, kv_tokens, kv_tokens)
            attn_out = self.cross_attn_norm(queries + attn_out)
            query_mean = attn_out.mean(dim=1)

            pooled = torch.cat([cls_proj, reg_mean, patch_attn, query_mean], dim=1)
            return pooled

        def forward(self, left_img, center_img, right_img):
            pooled_left = self._extract_features(left_img)
            pooled_center = self._extract_features(center_img)
            pooled_right = self._extract_features(right_img)

            mu_left = self.mean_head(pooled_left)
            mu_center = self.mean_head(pooled_center)
            mu_right = self.mean_head(pooled_right)

            logvar_left = torch.clamp(self.logvar_head(pooled_left), -6, 3)
            logvar_center = torch.clamp(self.logvar_head(pooled_center), -6, 3)
            logvar_right = torch.clamp(self.logvar_head(pooled_right), -6, 3)

            w_left = torch.exp(-logvar_left)
            w_center = torch.exp(-logvar_center)
            w_right = torch.exp(-logvar_right)
            w_sum = w_left + w_center + w_right + 1e-6

            mu_fused = (w_left * mu_left + w_center * mu_center + w_right * mu_right) / w_sum
            return mu_fused

    # Image preprocessing - MUST MATCH original V5 training exactly!
    # Original uses H x H square crops with overlapping regions, NOT 1/3 strips
    def load_and_preprocess(img_path, img_size):
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]

        # Same cropping logic as original V5 training
        if W >= 2 * H:
            crop_size = H
            left = img[:, :crop_size, :]
            center_start = (W - crop_size) // 2
            center = img[:, center_start:center_start + crop_size, :]
            right = img[:, W - crop_size:, :]
        else:
            left = img
            center = img
            right = img

        left = cv2.resize(left, (img_size, img_size))
        center = cv2.resize(center, (img_size, img_size))
        right = cv2.resize(right, (img_size, img_size))

        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])

        def to_tensor(view):
            view = view.astype(np.float32) / 255.0
            view = (view - mean) / std
            view = view.transpose(2, 0, 1)
            return torch.from_numpy(view).float()

        return to_tensor(left), to_tensor(center), to_tensor(right)

    # Load training data
    data_path = Path(DATA_DIR)
    raw_df = pd.read_csv(data_path / "train.csv")

    # Get unique images with targets
    img_data = []
    targets = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]
    for img_path in raw_df["image_path"].unique():
        img_rows = raw_df[raw_df["image_path"] == img_path]
        first_row = img_rows.iloc[0]
        row_data = {"image_path": img_path, "State": first_row["State"]}

        # Check if all target values exist for this image
        available_targets = img_rows["target_name"].values
        if all(t in available_targets for t in targets):
            for t in targets:
                row_data[t] = img_rows[img_rows["target_name"] == t]["target"].values[0]
            img_data.append(row_data)

    df = pd.DataFrame(img_data)
    print(f"Total images: {len(df)}")

    # Create fold splits - same as training
    kfold = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])

    # Store OOF predictions
    oof_predictions = {}
    target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]

    for fold, (train_idx, val_idx) in enumerate(kfold.split(df)):
        print(f"\n{'='*60}")
        print(f"Fold {fold}")
        print(f"{'='*60}")

        val_df = df.iloc[val_idx].reset_index(drop=True)
        print(f"Validation samples: {len(val_df)}")

        # Load model for this fold
        weights_path = weights_dir / f"dinov3_vitl_3stream_v5_finetuned_fold{fold}.pth"
        print(f"Loading weights: {weights_path}")

        model = DINOv3NativeHeadFineTuned(
            model_name=dinov3_model_name,
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            dropout=CONFIG["dropout"],
            num_register_tokens=CONFIG["num_register_tokens"],
            num_query_tokens=CONFIG["num_query_tokens"],
            num_attn_heads=CONFIG["num_attn_heads"],
            attn_dropout=CONFIG["attn_dropout"],
            gate_temp=CONFIG["gate_temp"],
        )

        state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state_dict)
        model = model.to(device)
        model.eval()

        # Generate predictions for validation set
        for idx, row in tqdm(val_df.iterrows(), total=len(val_df), desc=f"Fold {fold}"):
            img_path = data_path / row["image_path"]

            left, center, right = load_and_preprocess(img_path, CONFIG["img_size"])
            left = left.unsqueeze(0).to(device)
            center = center.unsqueeze(0).to(device)
            right = right.unsqueeze(0).to(device)

            with torch.no_grad():
                pred = model(left, center, right).cpu().numpy()[0]

            # Store prediction and ground truth
            oof_predictions[row["image_path"]] = {
                "fold": fold,
                "pred_clover": float(pred[0]),
                "pred_dead": float(pred[1]),
                "pred_green": float(pred[2]),
                "true_clover": float(row["Dry_Clover_g"]),
                "true_dead": float(row["Dry_Dead_g"]),
                "true_green": float(row["Dry_Green_g"]),
            }

        # Clean up
        del model
        torch.cuda.empty_cache()

    # Calculate OOF metrics
    print("\n" + "="*60)
    print("OOF Metrics")
    print("="*60)

    all_preds = []
    all_true = []
    for img_path, data in oof_predictions.items():
        all_preds.append([data["pred_clover"], data["pred_dead"], data["pred_green"]])
        all_true.append([data["true_clover"], data["true_dead"], data["true_green"]])

    all_preds = np.array(all_preds)
    all_true = np.array(all_true)

    from sklearn.metrics import r2_score, mean_squared_error

    for i, name in enumerate(target_cols):
        r2 = r2_score(all_true[:, i], all_preds[:, i])
        rmse = np.sqrt(mean_squared_error(all_true[:, i], all_preds[:, i]))
        print(f"  {name}: R²={r2:.4f}, RMSE={rmse:.2f}")

    # Overall R²
    overall_r2 = r2_score(all_true.flatten(), all_preds.flatten())
    print(f"\n  Overall R²: {overall_r2:.4f}")

    # Save OOF predictions
    output_path = Path(DATA_DIR) / "dinov3_v5_oof_predictions.json"
    with open(output_path, "w") as f:
        json.dump(oof_predictions, f, indent=2)

    vol.commit()
    print(f"\nSaved OOF predictions to {output_path}")

    return {"overall_r2": overall_r2, "n_samples": len(oof_predictions)}


@app.local_entrypoint()
def main():
    result = generate_oof.remote()
    print(f"\nResult: {result}")
