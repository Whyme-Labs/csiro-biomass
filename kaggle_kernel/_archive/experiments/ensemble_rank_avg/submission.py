"""
DINOv3 V5 + DINOv2 V17 Ensemble with RANK AVERAGING
====================================================
Rank averaging often beats raw averaging - converts to ranks, averages ranks,
maps back to values using training distribution.
"""

import os
import sys
import subprocess

IS_KAGGLE = os.path.exists("/kaggle")
if IS_KAGGLE:
    CUSTOM_LIB = '/tmp/custom_lib'
    WHEEL_DIR = '/kaggle/input/transformers-dev-wheel'
    os.makedirs(CUSTOM_LIB, exist_ok=True)

    wheels_to_install = [
        'typing_extensions-4.15.0-py3-none-any.whl',
        'packaging-25.0-py3-none-any.whl',
        'filelock-3.20.2-py3-none-any.whl',
        'fsspec-2025.12.0-py3-none-any.whl',
        'tqdm-4.67.1-py3-none-any.whl',
        'requests-2.32.5-py3-none-any.whl',
        'safetensors-0.7.0-cp38-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl',
        'huggingface_hub-1.2.3-py3-none-any.whl',
        'tokenizers-0.22.0-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl',
        'transformers-5.0.0.dev0-py3-none-any.whl',
    ]

    for wheel in wheels_to_install:
        wheel_path = f'{WHEEL_DIR}/{wheel}'
        if os.path.exists(wheel_path):
            subprocess.run([sys.executable, '-m', 'pip', 'install', wheel_path,
                          '--target', CUSTOM_LIB, '--no-deps', '-q'], check=True)

    sys.path.insert(0, CUSTOM_LIB)

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from scipy.stats import rankdata
import gc
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = Path("/kaggle/input/csiro-biomass")
DINOV3_WEIGHTS_DIR = Path("/kaggle/input/dinov3-vitl-3stream-v5-weights")
DINOV3_MODEL_PATH = "/kaggle/input/dinov3-vitl16-model"
DINOV2_WEIGHTS_DIR = Path("/kaggle/input/dinov2-v17-3stream-weights")
DINOV2_BACKBONE_DIR = Path("/kaggle/input/dinov2-large-pretrained")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DINOV3_CONFIG = {
    "img_size": 576, "n_targets": 3, "hidden_dim": 512, "proj_dim": 256,
    "dropout": 0.1, "model_name": DINOV3_MODEL_PATH, "num_register_tokens": 4,
    "num_query_tokens": 4, "num_attn_heads": 4, "attn_dropout": 0.1, "gate_temp": 1.0,
}

DINOV2_CONFIG = {
    "img_size": 576, "n_targets": 3, "hidden_dim": 512, "proj_dim": 256,
    "dropout": 0.1, "backbone_name": "vit_large_patch14_dinov2.lvd142m",
}


class DINOv3NativeHeadFineTuned(nn.Module):
    def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                 dropout=0.1, num_register_tokens=4, num_query_tokens=4,
                 num_attn_heads=4, attn_dropout=0.1, gate_temp=1.0):
        super().__init__()
        from transformers import AutoModel
        self.backbone = AutoModel.from_pretrained(model_name, torch_dtype=torch.float32,
            output_hidden_states=True, local_files_only=True)
        self.embed_dim = self.backbone.config.hidden_size
        self.num_register_tokens = num_register_tokens
        self.gate_temp = gate_temp

        self.proj = nn.Sequential(nn.LayerNorm(self.embed_dim), nn.Linear(self.embed_dim, proj_dim),
            nn.GELU(), nn.Dropout(dropout))
        self.patch_gate = nn.Sequential(nn.Linear(proj_dim, proj_dim // 4), nn.GELU(),
            nn.Linear(proj_dim // 4, 1))
        self.query_tokens = nn.Parameter(torch.randn(1, num_query_tokens, proj_dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(embed_dim=proj_dim, num_heads=num_attn_heads,
            dropout=attn_dropout, batch_first=True)
        self.cross_attn_norm = nn.LayerNorm(proj_dim)
        pooled_dim = proj_dim * 4
        self.mean_head = nn.Sequential(nn.Linear(pooled_dim, hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, n_targets))
        self.logvar_head = nn.Sequential(nn.Linear(pooled_dim, hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, n_targets))

    def _extract_features(self, pixel_values):
        outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
        hidden = outputs.last_hidden_state
        B, R = hidden.shape[0], self.num_register_tokens
        cls_proj = self.proj(hidden[:, 0])
        reg_proj = self.proj(hidden[:, 1:1+R])
        patch_proj = self.proj(hidden[:, 1+R:])
        reg_mean = reg_proj.mean(dim=1)
        gate_weights = F.softmax(self.patch_gate(patch_proj) / self.gate_temp, dim=1)
        patch_attn = (gate_weights * patch_proj).sum(dim=1)
        kv_tokens = torch.cat([reg_proj, patch_proj], dim=1)
        queries = self.query_tokens.expand(B, -1, -1)
        attn_out, _ = self.cross_attn(queries, kv_tokens, kv_tokens)
        query_mean = self.cross_attn_norm(queries + attn_out).mean(dim=1)
        return torch.cat([cls_proj, reg_mean, patch_attn, query_mean], dim=1)

    def forward(self, left_img, center_img, right_img):
        pools = [self._extract_features(x) for x in [left_img, center_img, right_img]]
        mus = [self.mean_head(p) for p in pools]
        logvars = [torch.clamp(self.logvar_head(p), -6, 3) for p in pools]
        ws = [torch.exp(-lv) for lv in logvars]
        w_sum = sum(ws) + 1e-6
        return sum(w * mu for w, mu in zip(ws, mus)) / w_sum


class DINOv2ThreeStream(nn.Module):
    def __init__(self, backbone_name, n_targets=3, hidden_dim=512, proj_dim=256, dropout=0.1):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=False, num_classes=0)
        self.embed_dim = self.backbone.embed_dim
        self.proj = nn.Sequential(nn.LayerNorm(self.embed_dim), nn.Linear(self.embed_dim, proj_dim),
            nn.GELU(), nn.Dropout(dropout))
        pooled_dim = proj_dim * 2
        self.mean_head = nn.Sequential(nn.Linear(pooled_dim, hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, n_targets))
        self.logvar_head = nn.Sequential(nn.Linear(pooled_dim, hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, n_targets))

    def _extract_features(self, pixel_values):
        features = self.backbone.forward_features(pixel_values)
        cls_token = features[:, 0]
        patch_tokens = features[:, 1:]
        cls_proj = self.proj(cls_token)
        patch_proj = self.proj(patch_tokens)
        avg_pool = patch_proj.mean(dim=1)
        return torch.cat([cls_proj, avg_pool], dim=1)

    def forward(self, left_img, center_img, right_img):
        pools = [self._extract_features(x) for x in [left_img, center_img, right_img]]
        mus = [self.mean_head(p) for p in pools]
        logvars = [torch.clamp(self.logvar_head(p), -6, 3) for p in pools]
        ws = [torch.exp(-lv) for lv in logvars]
        w_sum = sum(ws) + 1e-6
        return sum(w * mu for w, mu in zip(ws, mus)) / w_sum


def preprocess_dinov3(img_path, img_size=576):
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]
    if W >= 2 * H:
        cs = H
        crops = [img[:, :cs], img[:, (W-cs)//2:(W-cs)//2+cs], img[:, W-cs:]]
    else:
        crops = [img, img, img]
    tensors = []
    for crop in crops:
        crop = cv2.resize(crop, (img_size, img_size))
        crop = (crop.astype(np.float32) / 255.0 - mean) / std
        tensors.append(torch.from_numpy(crop).permute(2, 0, 1).float())
    return tensors


def preprocess_dinov2(img_path, img_size=576):
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]
    if W >= 2 * H:
        cs = H
        crops = [img[:, :cs], img[:, (W-cs)//2:(W-cs)//2+cs], img[:, W-cs:]]
    else:
        crops = [img, img, img]
    tensors = []
    for crop in crops:
        crop = cv2.resize(crop, (img_size, img_size))
        crop = (crop.astype(np.float32) / 255.0 - mean) / std
        tensors.append(torch.from_numpy(crop).permute(2, 0, 1).float())
    return tensors


def rank_average(preds_list):
    """Rank averaging across predictions."""
    n_samples = len(preds_list[0])
    n_targets = preds_list[0][0].shape[0] if hasattr(preds_list[0][0], 'shape') else 3

    # Convert to arrays
    all_preds = []
    for preds in preds_list:
        arr = np.array([p for p in preds])  # (n_samples, n_targets)
        all_preds.append(arr)

    # Rank average per target
    result = np.zeros((n_samples, n_targets))
    for t in range(n_targets):
        ranks = []
        for arr in all_preds:
            ranks.append(rankdata(arr[:, t]))
        avg_rank = np.mean(ranks, axis=0)
        # Map ranks back to values using mean of all predictions
        combined = np.concatenate([arr[:, t] for arr in all_preds])
        sorted_vals = np.sort(combined)
        # Interpolate
        result[:, t] = np.interp(avg_rank, np.arange(1, n_samples + 1),
                                  np.sort(np.mean([arr[:, t] for arr in all_preds], axis=0)))
    return result


def main():
    print("=" * 60)
    print("RANK AVERAGING ENSEMBLE")
    print("=" * 60)

    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Collect raw predictions from both models
    dinov3_preds_list = []  # List of (n_images, 3) arrays per fold
    dinov2_preds_list = []

    # DINOv3
    print("\n=== DINOv3 V5 ===")
    for fold in range(5):
        model = DINOv3NativeHeadFineTuned(
            model_name=DINOV3_CONFIG["model_name"],
            n_targets=DINOV3_CONFIG["n_targets"],
            hidden_dim=DINOV3_CONFIG["hidden_dim"],
            proj_dim=DINOV3_CONFIG["proj_dim"],
            dropout=DINOV3_CONFIG["dropout"],
            num_register_tokens=DINOV3_CONFIG["num_register_tokens"],
            num_query_tokens=DINOV3_CONFIG["num_query_tokens"],
            num_attn_heads=DINOV3_CONFIG["num_attn_heads"],
            attn_dropout=DINOV3_CONFIG["attn_dropout"],
            gate_temp=DINOV3_CONFIG["gate_temp"],
        )
        weights_path = DINOV3_WEIGHTS_DIR / f"dinov3_vitl_3stream_v5_finetuned_fold{fold}.pth"
        model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=False))
        model = model.to(device).eval()

        fold_preds = []
        with torch.no_grad():
            for img_path in tqdm(test_images, desc=f"DINOv3 Fold {fold}"):
                l, c, r = preprocess_dinov3(DATA_DIR / img_path, DINOV3_CONFIG["img_size"])
                pred = model(l.unsqueeze(0).to(device), c.unsqueeze(0).to(device),
                           r.unsqueeze(0).to(device)).cpu().numpy()[0]
                fold_preds.append(np.clip(pred, 0, None))
        dinov3_preds_list.append(fold_preds)
        del model; gc.collect(); torch.cuda.empty_cache()

    # DINOv2
    print("\n=== DINOv2 V17 ===")
    for fold in range(5):
        model = DINOv2ThreeStream(
            backbone_name=DINOV2_CONFIG["backbone_name"],
            n_targets=DINOV2_CONFIG["n_targets"],
            hidden_dim=DINOV2_CONFIG["hidden_dim"],
            proj_dim=DINOV2_CONFIG["proj_dim"],
            dropout=DINOV2_CONFIG["dropout"],
        )
        weights_path = DINOV2_WEIGHTS_DIR / f"dinov2_v17_3stream_fold{fold}.pth"
        state = torch.load(weights_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state)
        model = model.to(device).eval()

        fold_preds = []
        with torch.no_grad():
            for img_path in tqdm(test_images, desc=f"DINOv2 Fold {fold}"):
                l, c, r = preprocess_dinov2(DATA_DIR / img_path, DINOV2_CONFIG["img_size"])
                pred = model(l.unsqueeze(0).to(device), c.unsqueeze(0).to(device),
                           r.unsqueeze(0).to(device)).cpu().numpy()[0]
                fold_preds.append(np.clip(pred, 0, None))
        dinov2_preds_list.append(fold_preds)
        del model; gc.collect(); torch.cuda.empty_cache()

    # Average within each model first
    print("\n=== RANK AVERAGING ===")
    dinov3_avg = np.mean([np.array(p) for p in dinov3_preds_list], axis=0)
    dinov2_avg = np.mean([np.array(p) for p in dinov2_preds_list], axis=0)

    # Rank average between models
    n_images = len(test_images)
    final_preds = np.zeros((n_images, 3))
    for t in range(3):
        r1 = rankdata(dinov3_avg[:, t])
        r2 = rankdata(dinov2_avg[:, t])
        avg_rank = (r1 + r2) / 2
        # Map back using combined sorted values
        combined_sorted = np.sort(np.concatenate([dinov3_avg[:, t], dinov2_avg[:, t]]))
        percentiles = (avg_rank - 1) / (n_images - 1) * 100 if n_images > 1 else np.zeros_like(avg_rank)
        final_preds[:, t] = np.percentile(combined_sorted, percentiles) if n_images > 1 else (dinov3_avg[:, t] + dinov2_avg[:, t]) / 2

    # Create submission
    image_predictions = {}
    for i, img_path in enumerate(test_images):
        pred = np.clip(final_preds[i], 0, None)
        image_predictions[img_path] = {
            "Dry_Clover_g": float(pred[0]),
            "Dry_Dead_g": float(pred[1]),
            "Dry_Green_g": float(pred[2]),
            "Dry_Total_g": float(pred[0] + pred[1] + pred[2]),
            "GDM_g": float(pred[0] + pred[2]),
        }

    submission = []
    for _, row in test_df.iterrows():
        pred_value = image_predictions[row["image_path"]][row["target_name"]]
        submission.append({"sample_id": row["sample_id"], "target": pred_value})

    pd.DataFrame(submission).to_csv("submission.csv", index=False)
    print(f"Submission saved: {len(submission)} rows")


if __name__ == "__main__":
    main()
