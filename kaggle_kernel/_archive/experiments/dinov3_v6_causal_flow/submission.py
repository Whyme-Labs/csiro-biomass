"""
DINOv3 V6 Causal Flow Queries Ensemble
=======================================
- 5-fold ensemble with causal flow query architecture
- TTA with horizontal flip
- Inspired by DeepSeek OCR V2 / DeepEncoder V2
"""

import os
import sys
import subprocess

# ============================================================================
# Install DINOv3 dependencies
# ============================================================================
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
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from tqdm import tqdm
import gc

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ============================================================================
# Config - Must match training exactly!
# ============================================================================
if IS_KAGGLE:
    DATA_DIR = Path("/kaggle/input/csiro-biomass")
    WEIGHTS_DIR = Path("/kaggle/input/dinov3-v6-cf-weights")
    DINOV3_MODEL_PATH = str(Path("/kaggle/input/dinov3-vitl16-model"))
else:
    DATA_DIR = Path("/kaggle/input/csiro-biomass")
    WEIGHTS_DIR = Path("/tmp/dinov3_v6_cf_weights")
    DINOV3_MODEL_PATH = str(Path("/tmp/dinov3_vitl16"))

N_FOLDS = 5

CONFIG = {
    "img_size": 576,
    "n_targets": 3,
    "hidden_dim": 512,
    "proj_dim": 256,
    "dropout": 0.1,
    "model_name": DINOV3_MODEL_PATH,
    "num_register_tokens": 4,
    # V6 Causal Flow specific
    "num_queries": 32,
    "num_query_layers": 2,
    "num_query_heads": 8,
    "query_dropout": 0.1,
}

print("=" * 60)
print("DINOv3 V6 Causal Flow Queries Ensemble")
print(f"Folds: {N_FOLDS}, TTA: horizontal flip")
print(f"Queries: {CONFIG['num_queries']}, Layers: {CONFIG['num_query_layers']}")
print("=" * 60)


# ============================================================================
# MODEL DEFINITION - Must match training exactly!
# ============================================================================
class CausalFlowQueryHead(nn.Module):
    """Causal Flow Query Head - queries attend to tokens and previous queries."""
    def __init__(self, embed_dim, proj_dim=256, num_queries=32,
                 num_layers=2, num_heads=8, dropout=0.1):
        super().__init__()
        self.num_queries = num_queries
        self.num_layers = num_layers
        self.proj_dim = proj_dim

        self.queries = nn.Parameter(torch.randn(1, num_queries, proj_dim) * 0.02)

        self.cross_attn_layers = nn.ModuleList([
            nn.MultiheadAttention(proj_dim, num_heads, dropout=dropout, batch_first=True)
            for _ in range(num_layers)
        ])

        self.self_attn_layers = nn.ModuleList([
            nn.MultiheadAttention(proj_dim, num_heads, dropout=dropout, batch_first=True)
            for _ in range(num_layers)
        ])

        self.cross_norms = nn.ModuleList([nn.LayerNorm(proj_dim) for _ in range(num_layers)])
        self.self_norms = nn.ModuleList([nn.LayerNorm(proj_dim) for _ in range(num_layers)])

        self.ffn_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(proj_dim, proj_dim * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(proj_dim * 4, proj_dim),
                nn.Dropout(dropout)
            )
            for _ in range(num_layers)
        ])
        self.ffn_norms = nn.ModuleList([nn.LayerNorm(proj_dim) for _ in range(num_layers)])

        causal_mask = torch.triu(torch.ones(num_queries, num_queries), diagonal=1).bool()
        self.register_buffer("causal_mask", causal_mask)

    def forward(self, tokens):
        B = tokens.shape[0]
        queries = self.queries.expand(B, -1, -1)

        for i in range(self.num_layers):
            cross_out, _ = self.cross_attn_layers[i](queries, tokens, tokens)
            queries = self.cross_norms[i](queries + cross_out)

            self_out, _ = self.self_attn_layers[i](
                queries, queries, queries,
                attn_mask=self.causal_mask
            )
            queries = self.self_norms[i](queries + self_out)

            ffn_out = self.ffn_layers[i](queries)
            queries = self.ffn_norms[i](queries + ffn_out)

        return queries


class DINOv3CausalFlowModel(nn.Module):
    """DINOv3 V6 with Causal Flow Queries."""
    def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                 dropout=0.1, num_register_tokens=4, num_queries=32,
                 num_query_layers=2, num_query_heads=8, query_dropout=0.1):
        super().__init__()

        from transformers import AutoModel
        self.backbone = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            output_hidden_states=True,
            local_files_only=True,
        )
        self.embed_dim = self.backbone.config.hidden_size
        self.n_targets = n_targets
        self.num_register_tokens = num_register_tokens
        self.num_queries = num_queries

        self.proj = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.query_head = CausalFlowQueryHead(
            embed_dim=self.embed_dim,
            proj_dim=proj_dim,
            num_queries=num_queries,
            num_layers=num_query_layers,
            num_heads=num_query_heads,
            dropout=query_dropout
        )

        self.target_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(proj_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1)
            )
            for _ in range(n_targets)
        ])

        self.global_head = nn.Sequential(
            nn.Linear(proj_dim * num_queries, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, n_targets)
        )

    def _extract_tokens(self, pixel_values):
        outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
        hidden = outputs.last_hidden_state
        tokens = self.proj(hidden)
        return tokens

    def forward(self, left_img, center_img, right_img):
        tokens_left = self._extract_tokens(left_img)
        tokens_center = self._extract_tokens(center_img)
        tokens_right = self._extract_tokens(right_img)

        all_tokens = torch.cat([tokens_left, tokens_center, tokens_right], dim=1)
        query_out = self.query_head(all_tokens)

        target_preds = []
        for i in range(self.n_targets):
            target_query = query_out[:, -(self.n_targets - i)]
            pred = self.target_heads[i](target_query)
            target_preds.append(pred)

        target_pred = torch.cat(target_preds, dim=1)

        global_feat = query_out.flatten(1)
        global_pred = self.global_head(global_feat)

        pred = 0.5 * target_pred + 0.5 * global_pred
        return pred


# ============================================================================
# Image Processing - H × H crops matching training
# ============================================================================
def load_and_preprocess(img, img_size):
    """Load and preprocess image with H × H square crops."""
    H, W = img.shape[:2]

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


def load_and_preprocess_flipped(img, img_size):
    """TTA: Horizontally flipped version."""
    H, W = img.shape[:2]

    if W >= 2 * H:
        crop_size = H
        left = img[:, :crop_size, :]
        center_start = (W - crop_size) // 2
        center = img[:, center_start:center_start + crop_size, :]
        right = img[:, W - crop_size:, :]
    else:
        left = img.copy()
        center = img.copy()
        right = img.copy()

    # Flip and swap
    left_flipped = cv2.flip(right, 1)
    center_flipped = cv2.flip(center, 1)
    right_flipped = cv2.flip(left, 1)

    left_flipped = cv2.resize(left_flipped, (img_size, img_size))
    center_flipped = cv2.resize(center_flipped, (img_size, img_size))
    right_flipped = cv2.resize(right_flipped, (img_size, img_size))

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    def to_tensor(view):
        view = view.astype(np.float32) / 255.0
        view = (view - mean) / std
        view = view.transpose(2, 0, 1)
        return torch.from_numpy(view).float()

    return to_tensor(left_flipped), to_tensor(center_flipped), to_tensor(right_flipped)


# ============================================================================
# Main Inference
# ============================================================================
def main():
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    print(f"\nLoading {N_FOLDS} fold models...")
    models = []
    for fold in range(N_FOLDS):
        print(f"  Loading fold {fold}...")
        model = DINOv3CausalFlowModel(
            model_name=CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            dropout=CONFIG["dropout"],
            num_register_tokens=CONFIG["num_register_tokens"],
            num_queries=CONFIG["num_queries"],
            num_query_layers=CONFIG["num_query_layers"],
            num_query_heads=CONFIG["num_query_heads"],
            query_dropout=CONFIG["query_dropout"],
        )

        weights_path = WEIGHTS_DIR / f"dinov3_v6_cf_fold{fold}.pth"
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state_dict)
        model = model.to(device)
        model.eval()
        models.append(model)
        print(f"    Loaded weights from {weights_path}")

    print("All models loaded!")

    # Inference with ensemble
    image_predictions = {}

    for img_idx, img_path in enumerate(tqdm(test_images, desc="Inference")):
        full_path = DATA_DIR / img_path
        img = cv2.cvtColor(cv2.imread(str(full_path)), cv2.COLOR_BGR2RGB)

        left, center, right = load_and_preprocess(img, CONFIG["img_size"])
        left = left.unsqueeze(0).to(device)
        center = center.unsqueeze(0).to(device)
        right = right.unsqueeze(0).to(device)

        left_f, center_f, right_f = load_and_preprocess_flipped(img, CONFIG["img_size"])
        left_f = left_f.unsqueeze(0).to(device)
        center_f = center_f.unsqueeze(0).to(device)
        right_f = right_f.unsqueeze(0).to(device)

        all_preds = []
        with torch.no_grad():
            for model in models:
                pred_orig = model(left, center, right).cpu().numpy()[0]
                pred_flip = model(left_f, center_f, right_f).cpu().numpy()[0]
                pred = (pred_orig + pred_flip) / 2.0
                all_preds.append(pred)

        pred = np.mean(all_preds, axis=0)
        pred = np.clip(pred, 0, None)

        if img_idx == 0:
            print(f"  First image predictions from each fold:")
            for i, p in enumerate(all_preds):
                print(f"    Fold {i}: {p}")
            print(f"  Ensemble average: {pred}")

        clover, dead, green = pred
        image_predictions[img_path] = {
            "Dry_Clover_g": float(clover),
            "Dry_Dead_g": float(dead),
            "Dry_Green_g": float(green),
            "Dry_Total_g": float(clover + dead + green),
            "GDM_g": float(clover + green),
        }

        if img_idx % 20 == 0:
            gc.collect()
            torch.cuda.empty_cache()

    print("\nCreating submission...")
    submission = []
    for _, row in test_df.iterrows():
        sample_id = row["sample_id"]
        img_path = row["image_path"]
        target_name = row["target_name"]
        pred_value = image_predictions[img_path][target_name]
        submission.append({"sample_id": sample_id, "target": pred_value})

    submission_df = pd.DataFrame(submission)
    submission_df.to_csv("submission.csv", index=False)
    print(f"Submission saved: {len(submission_df)} rows")
    print(submission_df.head(10))

    print("\nPrediction statistics:")
    for col in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g", "Dry_Total_g", "GDM_g"]:
        vals = [image_predictions[img][col] for img in test_images]
        print(f"  {col}: mean={np.mean(vals):.2f}, std={np.std(vals):.2f}")


if __name__ == "__main__":
    main()
