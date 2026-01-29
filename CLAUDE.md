# Biomass AI Project - Development Guide

## 🏁 COMPETITION CONCLUDED (Jan 28, 2026)

- **Final Private LB:** 0.60
- **Winner's Score:** 0.69
- **Final Rank:** 588
- **Best Public LB:** 0.72 (DINOv2 V17 3-Stream, DINOv3 V5)

See `kaggle_kernel/EXPERIMENTS.md` for full experiment log and lessons learned.

---

## ⚠️ CRITICAL: Always Check EXPERIMENTS.md First!

**Before suggesting ANY new experiment or approach:**
1. **READ `kaggle_kernel/EXPERIMENTS.md`** - This is the canonical source of truth
2. Check what has already been tried (and failed)
3. Check current best LB scores and what achieved them
4. Update EXPERIMENTS.md with results of any new experiments

---

## Kaggle Competition Workflow

### Training on Modal → Inference on Kaggle

**Why this approach:**
- Modal: A100 GPU (40GB+) - can train large models at high resolution (1000px)
- Kaggle: T4/P100 GPU (16GB) - limited memory, use for inference only

### Step-by-Step Workflow

#### 1. Train on Modal

**⚠️ ALWAYS use `--detach` for long training runs!**
```bash
# WRONG - training dies if terminal disconnects
modal run train_script.py

# CORRECT - training continues even if you close terminal
modal run --detach train_script.py
```

**Why `--detach` is critical:**
- Training runs for hours (DINOv2 = 3-6 hours per experiment)
- If terminal disconnects, SSH drops, or laptop sleeps → training DIES
- With `--detach`: training runs on Modal servers, survives disconnects
- Check status anytime: `modal app list` or Modal dashboard

**Monitor detached training:**
```bash
# List running apps
modal app list

# View logs (get app_id from dashboard or app list)
modal app logs <app_id>

# Stop if needed
modal app stop <app_id>
```

**CRITICAL: Save trained models during training WITH VERIFICATION!**
```python
import hashlib
import shutil
from pathlib import Path

def compute_md5(filepath):
    """Compute MD5 hash of a file."""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def save_weights_verified(state_dict, save_path, vol):
    """Save weights with verification to prevent corruption."""
    save_path = Path(save_path)
    temp_path = save_path.with_suffix('.pth.tmp')

    # Step 1: Save to temp file first
    print(f"  Saving weights to {save_path}...")
    torch.save(state_dict, temp_path)
    md5_before = compute_md5(temp_path)
    print(f"    MD5: {md5_before}")

    # Step 2: Verify temp file can be loaded
    try:
        loaded = torch.load(temp_path, map_location="cpu")
        if len(loaded) != len(state_dict):
            raise ValueError(f"Key count mismatch: {len(loaded)} vs {len(state_dict)}")
        del loaded
        print(f"    Verification passed!")
    except Exception as e:
        print(f"    VERIFICATION FAILED: {e}")
        temp_path.unlink()  # Delete corrupt file
        raise

    # Step 3: Move to final location
    if save_path.exists():
        save_path.unlink()
    shutil.move(str(temp_path), str(save_path))

    # Step 4: Commit to volume
    vol.commit()
    print(f"    Volume committed")

    # Step 5: Verify MD5 didn't change after commit
    md5_after = compute_md5(save_path)
    if md5_after != md5_before:
        raise ValueError(f"MD5 changed after commit! {md5_before} -> {md5_after}")

    return md5_before  # Return hash for manifest

# Usage in training loop:
if val_score > best_score:
    best_score = val_score
    best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

# After fold completes - save with verification
save_path = DATA_DIR / f"model_fold{fold}.pth"
md5_hash = save_weights_verified(best_model_state, save_path, vol)
md5_manifest[f"fold{fold}"] = {"md5": md5_hash, "r2": float(best_r2)}
```

**Save MD5 manifest for later verification:**
```python
import json
manifest = {
    "model": "model_name",
    "fold_results": fold_results,
    "files": md5_manifest  # {"fold0": {"md5": "abc123", "r2": 0.75}, ...}
}
with open(DATA_DIR / "manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)
vol.commit()
```

#### 2. Download trained weights from Modal (WITH VERIFICATION!)

**⚠️ CRITICAL: Always verify weights are not corrupted!**

Weights can get corrupted during:
- Modal volume save/commit
- Download from Modal to local
- Upload to Kaggle

**Step 2a: Compute MD5 hashes on Modal FIRST**
```python
# verify_weights_modal.py
import modal

vol = modal.Volume.from_name("biomass-data")
app = modal.App("verify-weights")

@app.function(volumes={"/data": vol})
def compute_md5():
    import hashlib
    import os

    results = {}
    for fold in range(5):
        path = f"/data/model_fold{fold}.pth"
        if os.path.exists(path):
            with open(path, "rb") as f:
                md5 = hashlib.md5(f.read()).hexdigest()
            size = os.path.getsize(path)
            results[fold] = {"md5": md5, "size": size}
            print(f"Fold {fold}: {md5} ({size / (1024*1024):.0f}MB)")
    return results

# Run: modal run verify_weights_modal.py
```

**Step 2b: Download weights**
```bash
mkdir -p /tmp/weights
modal volume get biomass-data model_fold0.pth /tmp/weights/
modal volume get biomass-data model_fold1.pth /tmp/weights/
# ... etc for all folds
```

**Step 2c: Verify local MD5 matches Modal MD5**
```bash
# Compute local MD5 hashes
md5sum /tmp/weights/*.pth

# Compare with Modal hashes - MUST MATCH EXACTLY!
# If mismatch: re-download that fold
```

**Step 2d: Verify weights can be loaded**
```python
import torch
for fold in range(5):
    path = f"/tmp/weights/model_fold{fold}.pth"
    try:
        state = torch.load(path, map_location="cpu")
        print(f"Fold {fold}: {len(state)} keys loaded OK")
    except Exception as e:
        print(f"Fold {fold}: CORRUPT! {e}")
```

#### 3. Upload weights to Kaggle as dataset
```bash
# Create dataset-metadata.json
{
  "title": "My Trained Weights",
  "id": "username/my-trained-weights",
  "licenses": [{"name": "CC0-1.0"}]
}

# Upload
kaggle datasets create -p /tmp/weights/
```

#### 4. Create inference-only Kaggle kernel

**CRITICAL: Match the EXACT pattern from working submissions!**

```python
# Load data
test_df = pd.read_csv(DATA_DIR / "test.csv")
test_images = test_df["image_path"].unique().tolist()

# Build predictions dict
image_predictions = {}
for i, img_path in enumerate(test_images):
    image_predictions[img_path] = {
        "Dry_Total_g": float(pred_total[i]),
        "GDM_g": float(pred_gdm[i]),
        # ... etc
    }

# Create submission - ITERATE OVER test_df, USE sample_id DIRECTLY
submission = []
for _, row in test_df.iterrows():
    sample_id = row["sample_id"]
    img_path = row["image_path"]
    target_name = row["target_name"]
    pred_value = image_predictions[img_path][target_name]
    submission.append({"sample_id": sample_id, "target": pred_value})

submission_df = pd.DataFrame(submission)
submission_df.to_csv("submission.csv", index=False)
```

#### 5. Update kernel-metadata.json
```json
{
  "id": "username/kernel-name",
  "title": "Kernel Title",
  "code_file": "submission.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": false,
  "dataset_sources": [
    "username/pretrained-weights",
    "username/trained-weights"
  ],
  "competition_sources": ["competition-name"]
}
```

#### 6. Push and verify
```bash
kaggle kernels push
kaggle kernels status username/kernel-name
kaggle kernels output username/kernel-name -p /tmp/output
```

---

## Common Errors & Solutions

### 1. "Notebook Threw Exception" on hidden test
**Causes:**
- Hidden test has more images than public test
- Memory issues (OOM)
- Path/format differences

**Solutions:**
- Use batch_size=1 for large images (1000px)
- Load one model at a time, clear GPU memory between folds:
```python
del model
gc.collect()
torch.cuda.empty_cache()
```
- Handle missing images gracefully
- Use exact submission pattern from working notebooks

### 2. CUDA Out of Memory
**Solutions:**
- Reduce image size for training OR use Modal (more GPU memory)
- Batch size 1 for inference
- Load models sequentially, not all at once

### 3. Submission format errors
**Solution:** Always iterate over `test_df` and use `sample_id` directly:
```python
for _, row in test_df.iterrows():
    sample_id = row["sample_id"]  # Use this directly!
```

### 4. Models not saved
**Solution:** Always save model state during training:
```python
best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
torch.save(best_model_state, save_path)
```

### 5. Weight Corruption Issues
**Symptoms:**
- `UnpicklingError` or `RuntimeError` when loading weights
- Model loads but produces garbage predictions
- MD5 hash mismatch between source and destination
- `state_dict` has wrong number of keys

**Common Causes:**
1. **Incomplete Modal volume commit** - Training interrupted before `vol.commit()`
2. **Incomplete download** - Network issues during `modal volume get`
3. **Kaggle upload corruption** - Large files (>1GB) sometimes corrupt
4. **Memory issues during save** - OOM while serializing large models

**Prevention (ALWAYS DO THIS):**
```bash
# 1. Compute MD5 on Modal
modal run verify_weights_modal.py

# 2. Download weights
modal volume get biomass-data *.pth /tmp/weights/

# 3. Compare MD5 hashes (MUST MATCH!)
md5sum /tmp/weights/*.pth

# 4. Test load locally
python -c "import torch; [print(f'Fold {i}: OK') for i in range(5) if torch.load(f'/tmp/weights/fold{i}.pth')]"

# 5. Only then upload to Kaggle
kaggle datasets create -p /tmp/weights/
```

**Debugging:**
```python
# Check what's in a checkpoint
checkpoint = torch.load("model.pth", map_location="cpu")
print(f"Keys: {len(checkpoint)}")
print(f"Sample keys: {list(checkpoint.keys())[:5]}")

# Verify expected keys exist
expected = ["backbone.", "head_left.", "head_right.", "view_gating."]
for prefix in expected:
    count = len([k for k in checkpoint.keys() if k.startswith(prefix)])
    print(f"{prefix}: {count} keys")
```

---

## ⚠️ CRITICAL: Training/Inference Alignment Checklist

**When writing inference code, ALWAYS verify these match the training code EXACTLY:**

### 1. Channel Order
```python
# WRONG - different order will produce garbage predictions!
x = np.stack([R, G, B, depth, exg, vari, gli], axis=0)

# CORRECT - must match training order exactly
x = np.stack([R, G, B, exg, vari, gli, depth], axis=0)  # If training uses this order
```

### 2. Vegetation Indices Formulas
```python
# Training formula - COPY EXACTLY, don't "improve" or simplify
exg = np.clip((2*G - R - B + 1) / 2, 0, 1)
vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
gli = np.clip(((2*G - R - B) / (2*G + R + B + eps) + 1) / 2, 0, 1)
```

### 3. Image Preprocessing Order
```python
# WRONG - normalize then resize
depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
depth = cv2.resize(depth, (IMAGE_SIZE, IMAGE_SIZE))

# CORRECT - resize first, then normalize (if training does it this way)
depth = cv2.resize(depth, (IMAGE_SIZE, IMAGE_SIZE))
depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
```

### 4. Input Image Size for Feature Extractors
```python
# If training resizes image BEFORE passing to depth model:
img_resized = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
depth = get_depth_map(img_resized)  # NOT original size!

# SAM3 might expect different size (e.g., 1024x1024)
img_1024 = cv2.resize(img, (1024, 1024))
sam3_feat = get_sam3_features(img_1024)
```

### 5. Output Activation Functions
```python
# If training uses softplus for positive outputs:
# Training: return F.softplus(self.head(fused))

# Inference MUST also use softplus!
def forward(self, x, sam3_feat):
    # ...
    return F.softplus(self.head(fused))  # NOT just self.head(fused)!
```

### 6. Color Space (BGR vs RGB)
```python
# cv2.imread returns BGR
img = cv2.imread(path)  # BGR

# Most models expect RGB - convert if training does
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# PIL Image.fromarray expects RGB
pil_image = Image.fromarray(img_rgb)  # NOT img (BGR)!
```

### 7. Normalization Constants
```python
# MUST match training exactly
MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5, 0.5])  # 7 channels
STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25, 0.25])

# Apply same normalization
for c in range(7):
    x[c] = (x[c] - MEAN[c]) / STD[c]
```

### 8. Residual Connection Weights
```python
# WRONG - arbitrary scaling that doesn't match training
backbone_feat = backbone_feat + 0.1 * attended

# CORRECT - must match training exactly (check what weight training uses!)
backbone_feat = backbone_feat + attended  # If training uses weight 1.0
```

### 9. Model Architecture Parameters (timm)
```python
# MUST match ALL training timm.create_model() parameters
self.backbone = timm.create_model(
    "convnext_base.fb_in22k_ft_in1k",
    pretrained=False,  # Load weights from checkpoint
    num_classes=0,
    in_chans=7,
    global_pool="avg"  # MUST match training! Don't assume defaults!
)
```

### Alignment Verification Checklist

Before pushing inference code, verify:
- [ ] Channel order matches training exactly
- [ ] Vegetation indices formulas copied verbatim from training
- [ ] Image resize happens at same point in pipeline
- [ ] Depth/feature extractors receive same input size as training
- [ ] Output activation (softplus, relu, etc.) matches training
- [ ] Color space conversions match training
- [ ] Normalization constants and order match training
- [ ] Model architecture (layer sizes, dropout rates) matches training
- [ ] Residual connection weights match training (e.g., `+ attended` vs `+ 0.1 * attended`)
- [ ] timm.create_model() parameters match (especially global_pool!)

**PRO TIP:** Side-by-side diff the training `load_image_7ch()` function with inference preprocessing code!

---

## Memory Guidelines

| Image Size | Batch Size (Training) | Batch Size (Inference) | GPU Required |
|------------|----------------------|------------------------|--------------|
| 384px      | 16-32                | 8-16                   | 16GB         |
| 512px      | 8-16                 | 4-8                    | 16GB         |
| 768px      | 4-8                  | 2-4                    | 16GB         |
| 1000px     | 4-8                  | 1                      | 40GB (train), 16GB (infer) |

---

## Checklist Before Submission

- [ ] Trained models saved and uploaded to Kaggle dataset
- [ ] kernel-metadata.json includes all dataset sources
- [ ] enable_internet: false
- [ ] enable_gpu: true
- [ ] Submission format matches sample_submission.csv exactly
- [ ] Using test_df.iterrows() with sample_id directly
- [ ] Batch size appropriate for image size
- [ ] GPU memory cleared between model loads
- [ ] Tested on public test (check output log)

---

## ⚠️ Kaggle Kernel Metadata - Common Mistakes

### 1. Wrong Competition Slug
**Mistake:** Using incorrect competition source slug in `kernel-metadata.json`
```json
// WRONG - this slug doesn't exist
"competition_sources": ["csiro-pastures-biomass-quality"]

// CORRECT - use the actual competition slug
"competition_sources": ["csiro-biomass"]
```

**How to find correct slug:**
- Check existing working kernels: `grep -r "competition_sources" kaggle_kernel/*/kernel-metadata.json`
- Or look at the competition URL: `kaggle.com/competitions/SLUG-NAME`

### 2. Kernel ID/Slug Mismatch
**Mistake:** The kernel ID in metadata doesn't match the resolved URL slug on Kaggle
```json
// You push with this ID:
"id": "whymelabs/dinov2-2stream-v13-gating"

// But Kaggle resolves title "DINOv2 2-Stream V13 Gating Submission" to:
// whymelabs/dinov2-2-stream-v13-gating-submission

// This causes 409 Conflict errors on subsequent pushes!
```

**Solution:** After first push, check the actual kernel URL and update the ID to match:
```json
"id": "whymelabs/dinov2-2-stream-v13-gating-submission"  // Match the URL!
```

### 3. Wrong Username in Dataset/Kernel References
**Mistake:** Using wrong Kaggle username in metadata
```json
// WRONG - if your Kaggle username is "whymelabs"
"dataset_sources": ["sohweimeng/dinov2-large-pretrained"]

// CORRECT
"dataset_sources": ["whymelabs/dinov2-large-pretrained"]
```

**Solution:** Always verify your Kaggle username with `kaggle datasets list --user YOUR_USERNAME`

### 4. Dataset Not Ready When Kernel Runs
**Mistake:** Pushing kernel before dataset upload completes
```
FileNotFoundError: [Errno 2] No such file or directory: '/kaggle/input/my-weights/...'
```

**Solution:**
1. Wait for dataset creation to complete: `kaggle datasets status username/dataset-name`
2. Verify dataset is listed: `kaggle datasets list --user username`

### 5. ⚠️ CRITICAL: `kaggle datasets version` REPLACES ALL FILES!

**Mistake:** Trying to update a single file in a multi-file dataset using `kaggle datasets version`

```bash
# Dataset has 25 files (folds 0-4 for seeds 42-45)
# Fold 4 is corrupted, you want to fix just that one file

# WRONG - This DELETES all other files!
mkdir /tmp/fix_fold4
cp fixed_fold4.pth /tmp/fix_fold4/
kaggle datasets version -p /tmp/fix_fold4/ -m "Fix corrupted fold4"
# Result: Dataset now only has fold4.pth, other 24 files are GONE!

# CORRECT - Must include ALL files in the directory
mkdir /tmp/all_weights
cp all_25_weight_files.pth /tmp/all_weights/
kaggle datasets version -p /tmp/all_weights/ -m "Fix corrupted fold4"
```

**Why this happens:**
- Kaggle's dataset versioning is a **complete replacement**, not incremental
- The new version contains ONLY what's in the specified directory
- There is NO way to update individual files - you must re-upload everything

**Prevention:**
1. Always keep a local copy of ALL dataset files
2. When updating, copy ALL files to the upload directory first
3. Then add/replace the specific file you want to change
4. Verify file count before uploading: `ls /tmp/upload_dir/ | wc -l`

**If you accidentally broke a dataset:**
1. You must re-upload ALL files to restore it
2. This requires sufficient Kaggle quota (check with `kaggle datasets list --user username`)
3. May need to delete old unused datasets to free quota first

---

## File Locations

- Modal training scripts: `kaggle_kernel/train_*_modal.py`
- Kaggle submission scripts: `kaggle_kernel/submission_*.py`
- Kernel metadata: `kaggle_kernel/kernel-metadata.json`
- Working reference: `kaggle_kernel/notebooks/simple-robust/biomass-simple-robust.py`

---

## 🎯 Progressive Finetuning Recipe (CRITICAL!)

**The optimal finetuning strategy uses 3-phase dynamic unfreezing.** Switch phases only when current phase plateaus (no improvement for N epochs).

### Phase 1: Frozen Backbone (Head Only)
```python
# Freeze entire backbone
for param in model.backbone.parameters():
    param.requires_grad = False

# Train only the regression head
optimizer = torch.optim.AdamW(model.head.parameters(), lr=1e-3)
```
- **When to switch:** Val loss plateaus for 3-5 epochs
- **Typical duration:** 5-15 epochs
- **Why:** Learn task-specific head without corrupting pretrained features

### Phase 2: LoRA on Last N Layers
```python
from peft import LoraConfig, get_peft_model

# Apply LoRA to last 2 layers only
num_layers = len(model.backbone.encoder.layers)
target_layers = list(range(num_layers - 2, num_layers))

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
    lora_dropout=0.1,
    layers_to_transform=target_layers,
)
model.backbone = get_peft_model(model.backbone, lora_config)

# Use smaller LR for LoRA params
optimizer = torch.optim.AdamW([
    {"params": lora_params, "lr": 5e-5},
    {"params": head_params, "lr": 1e-4}
])
```
- **When to switch:** Val loss plateaus for 3-5 epochs
- **Typical duration:** 5-15 epochs
- **Why:** Lightweight adaptation without full unfreeze

### Phase 3: Unfreeze Last N Layers (or LayerNorm only for large models)

**For standard models (DINOv2, SigLIP, ConvNeXt):**
```python
# Unfreeze last 4 layers
num_layers = len(model.backbone.encoder.layers)
for i, layer in enumerate(model.backbone.encoder.layers):
    if i >= num_layers - 4:
        for param in layer.parameters():
            param.requires_grad = True

# Use very small LR for unfrozen backbone
optimizer = torch.optim.AdamW([
    {"params": backbone_params, "lr": 1e-5},
    {"params": head_params, "lr": 1e-4}
])
```

**For very large models (DINOv3, ViT-G, etc.):**
```python
# Only unfreeze LayerNorm - prevents catastrophic forgetting
for name, param in model.backbone.named_parameters():
    if "norm" in name.lower() or "ln" in name.lower():
        param.requires_grad = True
    else:
        param.requires_grad = False
```
- **Why LayerNorm only:** Large models overfit fast; LayerNorm adapts distribution without corrupting features

### ⚠️ Strategy Differs by Backbone Family

**The framework is shared (Head → LoRA → Unfreeze), but WHERE you adapt, WHAT you pool, and WHAT you freeze differs significantly:**

---

#### 1. DINOv2 (Self-supervised, tolerant of pooling hacks)

**Best Strategy:** Head-only → **Unfreeze OR LoRA last 2-4 blocks**

| Phase | K (blocks) | Notes |
|-------|------------|-------|
| Head-only | - | Warm start |
| Unfreeze **OR** LoRA | 2 → 4 | Both work well |
| If plateau | Increase to 4 | Stable with small LR |

**What matters most:**
- Pooling and view geometry > fancy adapters (V15/V17 shows this)
- Avoid deep heads (overfit risk)

**Biggest gotcha:** Overfit via head capacity, not backbone

---

#### 2. DINOv3 (Modern but overfits easily)

**Best Strategy:** Head-only → **LoRA-first (K=1-2)** → LayerNorm only

| Phase | K (blocks) | Notes |
|-------|------------|-------|
| Head-only | - | Warm start |
| **LoRA (required)** | 1-2 | qkv+proj only |
| If plateau | Unfreeze **LayerNorm only** | Avoid full unfreeze! |

**Why gentler adaptation:**
- Stronger priors / register tokens
- Larger capacity → more overfit risk
- Need "small delta updates" not drifting weights

**Biggest gotcha:** Register tokens / weight drift with full unfreeze

---

#### 3. SigLIP2 NaFlex (MUST be treated differently!)

**Best Strategy:** **Pooling-first** → Head-only → LoRA (K=1-2) → LayerNorm only

**⚠️ NON-NEGOTIABLE REQUIREMENTS:**
1. **Mask-aware pooling** (ignore padded patches!) - CRITICAL
2. **Correct patch budget** (`max_num_patches`) - affects detail preservation
3. **Never use CLS-only pooling** - masked mean/GeM is much better

| Phase | K (blocks) | Notes |
|-------|------------|-------|
| **Fix pooling first** | - | This is 80% of the work |
| Head-only | - | Vision frozen |
| LoRA | 1-2 | Very conservative |
| If plateau | **LayerNorm only** | Never full unfreeze |

**Why ultra-conservative:**
- Already trained for discriminative alignment
- Tiny regression data → aggressive unfreeze overfits fast
- Wrong pooling = garbage, regardless of adaptation strategy

**Biggest gotcha:** Mask + patch budget correctness > adaptation strategy

---

### Quick Reference Cheat Sheet

| Backbone | Default Adaptation | K (blocks) | Plateau Response | Biggest Gotcha |
|----------|-------------------|-----------|------------------|----------------|
| **DINOv2** | Unfreeze **or** LoRA | 2 → 4 | Unfreeze last 2 blocks | Head capacity overfit |
| **DINOv3** | **LoRA-first** | 1-2 | Unfreeze LN only | Register tokens / drift |
| **SigLIP2 NaFlex** | **Pooling-first**, then LoRA | 1-2 | Unfreeze LN only | Mask + patch budget |
| **ConvNeXt** | Unfreeze stages | 1-2 stages | - | - |
| **Swin** | Unfreeze stages | 1-2 stages | - | - |

### Implementation Template

```python
class PhaseScheduler:
    """Track training phase and switch when plateauing."""

    def __init__(self, patience=5):
        self.phase = 1
        self.patience = patience
        self.best_loss = float('inf')
        self.plateau_counter = 0

    def step(self, val_loss, model, optimizer):
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.plateau_counter = 0
            return False  # No phase change

        self.plateau_counter += 1
        if self.plateau_counter >= self.patience:
            self.plateau_counter = 0
            self.phase += 1
            print(f"Switching to Phase {self.phase}")

            if self.phase == 2:
                self._apply_lora(model)
            elif self.phase == 3:
                self._unfreeze_layers(model)

            # Reset optimizer with new param groups
            self._reset_optimizer(model, optimizer)
            return True  # Phase changed

        return False
```

### Key Principles

1. **Never skip phases** - Each phase builds on the previous
2. **Patience is key** - Wait for true plateau (3-5 epochs), not just one bad epoch
3. **LR hierarchy:** backbone_lr << lora_lr << head_lr
4. **Always save best checkpoint from each phase** - Phase 2 might beat Phase 3
5. **Monitor carefully in Phase 3** - Watch for overfitting/catastrophic forgetting

---

## CV-LB Gap Analysis (Critical!)

### ⚠️ IMPORTANT: GroupKFold Does NOT Work!

**See EXPERIMENTS.md for full details.** GroupKFold by State was tested and FAILED:

| Fold | Holdout State | Val R² |
|------|---------------|--------|
| 1 | Tasmania | 0.36 |
| 2 | Victoria | 0.51 |
| 3 | **NSW** | **-5.97** ❌ |
| 4 | WA | 0.30 |
| **Mean** | - | **-1.20** |

**Why NSW failed:** 91% of NSW images have species (Fescue, Lucerne, Phalaris) that don't exist in other states.

### Actual CV-LB Comparison

| CV Method | CV Score | LB Score | Gap |
|-----------|----------|----------|-----|
| Random KFold | 0.76 | 0.56 | +0.20 (too optimistic) |
| GroupKFold by State | **-1.20** | 0.56 | **-1.76 (too pessimistic!)** |
| Frozen DINOv2 + XGBoost | 0.52 | 0.55 | -0.03 (most honest) |

### Recommended Approach

**For this competition, use FULL DATA TRAINING (no validation split):**
- GroupKFold is too strict due to species-state confounding
- Random KFold leaks information
- Best models (0.58 LB) were trained on full data
- Trust LB as the validation

### Best Domain Adaptation (from EXPERIMENTS.md)

SAM3 concept masks improved NSW from -5.97 to -3.55 (+2.42 gain) - best approach found so far.
