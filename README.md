# CSIRO Image2Biomass Prediction

Competition solution using DINOv2 with multi-scale feature extraction and physics-constrained regression.

## Architecture

```
DINOv2-B Backbone
    ↓
Multi-Scale Feature Extraction (layers 2, 5, 8, 11)
    ↓
Weighted Feature Fusion
    ↓
Constrained Regression Head
    ↓
3 Primitive Predictions → 5 Derived Targets
[Green, Dead, Clover] → [Green, Dead, Clover, GDM, Total]
```

**Key innovations:**
- Physics-constrained outputs: `softplus` ensures non-negativity, derived totals are always consistent
- Multi-scale fusion: captures both fine texture (clover) and coarse patterns (dead grass)
- Competition-aligned loss: weighted MSE on log1p-transformed targets

## Project Structure

```
biomass-ai/
├── configs/
│   └── default.py          # Training configuration
├── src/
│   ├── dataset.py          # Data loading and augmentation
│   ├── model.py            # DINOv2 + multi-scale + constrained head
│   ├── losses.py           # Competition loss and metrics
│   └── trainer.py          # Training loop
├── scripts/
│   └── kaggle_inference.py # Kaggle submission notebook
├── train_modal.py          # Modal cloud training
└── README.md
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -e .
```

### 2. Download Kaggle Data

```bash
# Install kaggle CLI
pip install kaggle

# Download competition data
kaggle competitions download -c csiro-biomass
unzip csiro-biomass.zip -d data/
```

Your data directory should look like:
```
data/
├── train.csv
├── test.csv
├── train_images/
│   ├── image_001.jpg
│   └── ...
├── test_images/
│   └── ...
└── sample_submission.csv
```

### 3. Set Up Modal

```bash
# Install Modal
pip install modal

# Authenticate
modal token new

# Create volumes
modal volume create biomass-data
modal volume create biomass-weights
modal volume create biomass-outputs
```

### 4. Upload Data to Modal

```bash
# Upload competition data
modal volume put biomass-data data/ /

# Verify upload
modal run train_modal.py --action setup
```

### 5. Download Pretrained Weights

```bash
# Download DINOv2 weights (runs on Modal, requires internet)
modal run train_modal.py::download_pretrained_weights
```

### 6. Train

```bash
# Train single fold (for testing)
modal run train_modal.py --action train_fold --fold 0

# Train all 5 folds in parallel
modal run train_modal.py --action train_all
```

### 7. Download Trained Weights

```bash
# List available checkpoints
modal run train_modal.py --action download_weights

# Download to local
modal volume get biomass-outputs / checkpoints/
```

### 8. Create Kaggle Submission

1. Upload trained weights to Kaggle as a Dataset
2. Create a new Kaggle notebook
3. Copy `scripts/kaggle_inference.py` into the notebook
4. Update paths and run

## Training Configuration

Edit `configs/default.py` or pass config to Modal:

```python
TRAIN_CONFIG = {
    "backbone": "dinov2_vitb14",  # or "dinov2_vitl14" for larger
    "image_size": 448,
    "batch_size": 16,
    "epochs": 50,
    "lr": 1e-4,
    "backbone_lr_mult": 0.1,
    "n_folds": 5,
    "patience": 10,
    "freeze_blocks": 8,           # Freeze first N transformer blocks
    "extract_layers": [2, 5, 8, 11],
    "fusion_type": "weighted",    # or "concat", "attention"
}
```

## Expected Costs (Modal)

| Component | GPU | Time | Cost |
|-----------|-----|------|------|
| Download weights | CPU | 5 min | ~$0.01 |
| Train 1 fold | A100 | 15 min | ~$0.50 |
| Train 5 folds | A100 | 15 min (parallel) | ~$2.50 |
| Full pipeline | A100 | ~2 hours | ~$5-10 |

**With $100 credits, you can run ~20+ full experiments.**

## Evaluation Metric

Weighted R² on log1p-transformed targets:

| Target | Weight |
|--------|--------|
| Dry_Green_g | 0.1 |
| Dry_Dead_g | 0.1 |
| Dry_Clover_g | 0.1 |
| GDM_g | 0.2 |
| Dry_Total_g | 0.5 |

The physics constraints ensure `Total = Green + Dead + Clover` and `GDM = Green + Clover` always hold.

## Tips for Improvement

1. **Add more backbones** for ensemble diversity (ConvNeXt, EfficientNet)
2. **Metadata distillation**: Train teacher with NDVI/height, distill to image-only student
3. **Adaptive patches**: Sample high-res patches from informative regions
4. **Pseudo-labeling**: Use confident predictions on test set for additional training

## License

MIT
