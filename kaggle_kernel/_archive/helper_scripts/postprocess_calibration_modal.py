"""
Post-Processing and Calibration for DINOv3 V5
==============================================
Generate OOF predictions and apply various calibration techniques:
1. Isotonic regression
2. Target-specific scaling
3. Platt scaling (temperature)
4. Extreme clipping
"""

import modal
import os

app = modal.App("postprocess-calibration")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

hf_secret = modal.Secret.from_name("huggingface-secret")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "transformers>=4.56.0", "opencv-python-headless",
        "pandas", "numpy<2", "tqdm", "scikit-learn",
        "safetensors", "huggingface_hub"
    )
)


@app.function(
    image=image,
    gpu="A100",
    timeout=7200,
    volumes={DATA_DIR: vol},
    secrets=[hf_secret]
)
def run_calibration():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from tqdm import tqdm
    from sklearn.model_selection import KFold
    from sklearn.metrics import r2_score
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LinearRegression
    from transformers import AutoModel
    import json
    import warnings
    import os
    warnings.filterwarnings("ignore")

    from huggingface_hub import login
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("POST-PROCESSING AND CALIBRATION")
    print("=" * 60)

    # Load data
    raw_df = pd.read_csv(data_path / "train.csv")
    img_data = []
    for img_path in raw_df["image_path"].unique():
        img_rows = raw_df[raw_df["image_path"] == img_path]
        first_row = img_rows.iloc[0]
        row_data = {"image_path": img_path, "State": first_row["State"]}
        for _, row in img_rows.iterrows():
            row_data[row["target_name"]] = row["target"]
        if all(t in row_data for t in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]):
            img_data.append(row_data)
    train_df = pd.DataFrame(img_data)
    print(f"Total images: {len(train_df)}")

    # ========================================
    # MODEL DEFINITION (from V5)
    # ========================================
    class DINOv3NativeHeadFineTuned(nn.Module):
        def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                     dropout=0.1, num_register_tokens=4, num_query_tokens=4,
                     num_attn_heads=4, attn_dropout=0.1, gate_temp=1.0):
            super().__init__()
            self.backbone = AutoModel.from_pretrained(model_name, torch_dtype=torch.float32)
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
            self.cross_attn = nn.MultiheadAttention(proj_dim, num_attn_heads, attn_dropout, batch_first=True)
            self.cross_attn_norm = nn.LayerNorm(proj_dim)

            pooled_dim = proj_dim * 4
            self.mean_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )
            self.logvar_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )

        def _extract_features(self, pixel_values):
            outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
            hidden = outputs.last_hidden_state
            B, R = hidden.shape[0], self.num_register_tokens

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

            return torch.cat([cls_proj, reg_mean, patch_attn, query_mean], dim=1)

        def forward(self, left_img, center_img, right_img, training=True):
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
            return {'pred': mu_fused}

    # ========================================
    # DATASET
    # ========================================
    class BiomassDataset3Stream(Dataset):
        def __init__(self, df, data_dir, img_size=576):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.img_size = img_size
            self.target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]
            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img = cv2.cvtColor(cv2.imread(str(self.data_dir / row["image_path"])), cv2.COLOR_BGR2RGB)
            H, W = img.shape[:2]

            if W >= 2 * H:
                crop_size = H
                left_crop = img[:, :crop_size, :]
                center_start = (W - crop_size) // 2
                center_crop = img[:, center_start:center_start + crop_size, :]
                right_crop = img[:, W - crop_size:, :]
            else:
                left_crop = center_crop = right_crop = img

            def process_crop(crop):
                crop = cv2.resize(crop, (self.img_size, self.img_size))
                crop = (crop.astype(np.float32) / 255.0 - self.mean) / self.std
                return torch.from_numpy(crop).permute(2, 0, 1).float()

            targets = torch.tensor([row[col] for col in self.target_cols], dtype=torch.float32)
            return {
                "left": process_crop(left_crop),
                "center": process_crop(center_crop),
                "right": process_crop(right_crop),
                "targets": targets,
                "idx": idx
            }

    def collate_fn(batch):
        return {
            "left": torch.stack([b["left"] for b in batch]),
            "center": torch.stack([b["center"] for b in batch]),
            "right": torch.stack([b["right"] for b in batch]),
            "targets": torch.stack([b["targets"] for b in batch]),
            "idx": [b["idx"] for b in batch]
        }

    def weighted_r2_score(y_true, y_pred):
        pred_clover = np.clip(y_pred[:, 0], 0, None)
        pred_dead = np.clip(y_pred[:, 1], 0, None)
        pred_green = np.clip(y_pred[:, 2], 0, None)
        true_clover, true_dead, true_green = y_true[:, 0], y_true[:, 1], y_true[:, 2]
        weights = {"clover": 0.1, "dead": 0.1, "green": 0.1, "gdm": 0.2, "total": 0.5}
        r2_clover = r2_score(np.log1p(true_clover), np.log1p(pred_clover))
        r2_dead = r2_score(np.log1p(true_dead), np.log1p(pred_dead))
        r2_green = r2_score(np.log1p(true_green), np.log1p(pred_green))
        r2_gdm = r2_score(np.log1p(true_green + true_clover), np.log1p(pred_green + pred_clover))
        r2_total = r2_score(np.log1p(true_green + true_dead + true_clover),
                           np.log1p(pred_green + pred_dead + pred_clover))
        weighted = sum(weights[k] * v for k, v in zip(
            ["clover", "dead", "green", "gdm", "total"],
            [r2_clover, r2_dead, r2_green, r2_gdm, r2_total]
        ))
        return weighted

    # ========================================
    # GENERATE OOF PREDICTIONS
    # ========================================
    print("\n=== Generating OOF Predictions ===")

    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros((len(train_df), 3))
    oof_targets = np.zeros((len(train_df), 3))

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        print(f"\nFold {fold}")
        val_fold = train_df.iloc[val_idx]

        # Load model
        weight_path = data_path / f"dinov3_vitl_3stream_v5_finetuned_fold{fold}.pth"
        if not weight_path.exists():
            print(f"  Weight not found: {weight_path}")
            continue

        model = DINOv3NativeHeadFineTuned(
            "facebook/dinov3-vitl16-pretrain-lvd1689m",
            n_targets=3, hidden_dim=512, proj_dim=256, dropout=0.1,
            num_register_tokens=4, num_query_tokens=4, num_attn_heads=4,
            attn_dropout=0.1, gate_temp=1.0
        ).to(device)

        state_dict = torch.load(weight_path, map_location=device)
        model.load_state_dict(state_dict)
        model.eval()
        print(f"  Loaded weights from {weight_path}")

        # Create dataloader with original indices
        val_dataset = BiomassDataset3Stream(val_fold, data_path, 576)
        val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False,
                               num_workers=2, collate_fn=collate_fn)

        # Predict
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Fold {fold} inference"):
                left = batch["left"].to(device)
                center = batch["center"].to(device)
                right = batch["right"].to(device)
                outputs = model(left, center, right, training=False)
                preds = outputs['pred'].cpu().numpy()
                targets = batch["targets"].numpy()
                batch_idx = batch["idx"]

                for i, idx in enumerate(batch_idx):
                    original_idx = val_idx[idx]
                    oof_preds[original_idx] = preds[i]
                    oof_targets[original_idx] = targets[i]

        del model
        torch.cuda.empty_cache()

    # ========================================
    # BASELINE SCORE
    # ========================================
    baseline_score = weighted_r2_score(oof_targets, oof_preds)
    print(f"\n=== BASELINE OOF Score: {baseline_score:.4f} ===")

    # ========================================
    # CALIBRATION METHODS
    # ========================================
    results = {"baseline": baseline_score}

    # 1. Clip extreme values
    print("\n=== Method 1: Clip Extremes ===")
    for clip_percentile in [1, 2, 5]:
        clipped_preds = oof_preds.copy()
        for i in range(3):
            low = np.percentile(oof_targets[:, i], clip_percentile)
            high = np.percentile(oof_targets[:, i], 100 - clip_percentile)
            clipped_preds[:, i] = np.clip(clipped_preds[:, i], low, high)
        score = weighted_r2_score(oof_targets, clipped_preds)
        print(f"  Clip {clip_percentile}%: {score:.4f} (delta: {score - baseline_score:+.4f})")
        results[f"clip_{clip_percentile}"] = score

    # 2. Isotonic Regression (per target)
    print("\n=== Method 2: Isotonic Regression ===")
    iso_preds = oof_preds.copy()
    for i, name in enumerate(["clover", "dead", "green"]):
        ir = IsotonicRegression(out_of_bounds="clip")
        # Use log space for isotonic (matches eval metric)
        ir.fit(np.log1p(oof_preds[:, i]), np.log1p(oof_targets[:, i]))
        iso_preds[:, i] = np.expm1(ir.predict(np.log1p(oof_preds[:, i])))
    score = weighted_r2_score(oof_targets, iso_preds)
    print(f"  Isotonic (log space): {score:.4f} (delta: {score - baseline_score:+.4f})")
    results["isotonic_log"] = score

    # 3. Linear scaling (per target)
    print("\n=== Method 3: Linear Scaling ===")
    linear_preds = oof_preds.copy()
    for i, name in enumerate(["clover", "dead", "green"]):
        lr = LinearRegression()
        lr.fit(oof_preds[:, i:i+1], oof_targets[:, i])
        linear_preds[:, i] = lr.predict(oof_preds[:, i:i+1])
    score = weighted_r2_score(oof_targets, linear_preds)
    print(f"  Linear scaling: {score:.4f} (delta: {score - baseline_score:+.4f})")
    results["linear_scaling"] = score

    # 4. Log-space linear scaling
    print("\n=== Method 4: Log-Space Linear Scaling ===")
    log_linear_preds = oof_preds.copy()
    for i, name in enumerate(["clover", "dead", "green"]):
        lr = LinearRegression()
        lr.fit(np.log1p(oof_preds[:, i:i+1]), np.log1p(oof_targets[:, i]))
        log_linear_preds[:, i] = np.expm1(lr.predict(np.log1p(oof_preds[:, i:i+1])))
    score = weighted_r2_score(oof_targets, log_linear_preds)
    print(f"  Log-space linear: {score:.4f} (delta: {score - baseline_score:+.4f})")
    results["log_linear_scaling"] = score

    # 5. Clip negatives only
    print("\n=== Method 5: Clip Negatives ===")
    clipped_neg = np.clip(oof_preds, 0, None)
    score = weighted_r2_score(oof_targets, clipped_neg)
    print(f"  Clip negatives: {score:.4f} (delta: {score - baseline_score:+.4f})")
    results["clip_negatives"] = score

    # 6. Temperature scaling (multiply by constant)
    print("\n=== Method 6: Temperature Scaling ===")
    for temp in [0.9, 0.95, 1.05, 1.1]:
        temp_preds = oof_preds * temp
        score = weighted_r2_score(oof_targets, temp_preds)
        print(f"  Temp {temp}: {score:.4f} (delta: {score - baseline_score:+.4f})")
        results[f"temp_{temp}"] = score

    # ========================================
    # SUMMARY
    # ========================================
    print("\n" + "=" * 60)
    print("CALIBRATION RESULTS SUMMARY")
    print("=" * 60)
    sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
    for name, score in sorted_results:
        delta = score - baseline_score
        marker = " ***" if delta > 0.001 else ""
        print(f"  {name:25s}: {score:.4f} (delta: {delta:+.4f}){marker}")

    best_method = sorted_results[0][0]
    best_score = sorted_results[0][1]
    print(f"\nBest method: {best_method} with score {best_score:.4f}")

    # Save OOF predictions for further analysis
    oof_df = train_df.copy()
    oof_df["pred_clover"] = oof_preds[:, 0]
    oof_df["pred_dead"] = oof_preds[:, 1]
    oof_df["pred_green"] = oof_preds[:, 2]
    oof_df.to_csv(data_path / "dinov3_v5_oof_predictions.csv", index=False)
    vol.commit()
    print(f"\nSaved OOF predictions to {data_path / 'dinov3_v5_oof_predictions.csv'}")

    return results


@app.local_entrypoint()
def main():
    result = run_calibration.remote()
    print(f"\nResults: {result}")
