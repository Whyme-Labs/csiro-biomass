# Multi-class Pretraining Analysis

## Results Summary
- **Pretraining**: Val IoU = 0.8237 (epoch 19), NaN at epoch 57+
- **Fine-tuning CV**: 0.7042 ± 0.0771
- **Baseline CV**: ~0.76
- **Conclusion**: Pretraining HURT performance (-0.06 R²)

## Root Causes

### 1. Incomplete Head Loading (BUG!)
```python
# train_multiclass_pretrained_modal.py lines 178-192
if 'coverage_head' in head_state:
    coverage_state = head_state['coverage_head']
    print("  Using pretrained hidden layers, reinitializing output")
    # BUG: Never actually loads the weights!
```

### 2. Activation Function Mismatch
| | Pretraining | Fine-tuning |
|--|-------------|-------------|
| Activation | `sigmoid` (0-1) | `softplus` (0-∞) |
| Target | Coverage % | Biomass (g) |

### 3. Task Mismatch
- Segmentation learns **pixel-level spatial features**
- Biomass needs **global aggregation of plant mass**
- Segmentation features may be too local for regression

### 4. NaN in AMP Training
- Started at epoch 57 (after best model saved at epoch 19)
- Likely cause: FP16 underflow with very small gradients at low LR

## Recommended Fixes

### Option A: Fix Current Approach (Medium Effort)
1. **Fix the head loading bug**
2. **Remove sigmoid from pretraining** - use raw outputs
3. **Match target scales** - normalize biomass to 0-1 range
4. **Add gradient clipping** before NaN happens
5. **Lower LR earlier** in pretraining schedule

### Option B: Regression-Only Pretraining (Better)
Instead of segmentation, pretrain with:
- **Task**: Predict pseudo-biomass from coverage masks
- **Target**: coverage_area × mean_height (proxy for mass)
- **Loss**: MSE on pseudo-biomass
- This aligns better with downstream task

### Option C: Contrastive Learning (Best Transfer)
- SimCLR/MoCo style self-supervised pretraining
- Learn general vegetation features without labels
- No task mismatch issues

### Option D: Direct Fine-tuning (Simplest)
- Skip pretraining entirely
- Use ImageNet weights + strong augmentations
- Current best (0.58 LB) uses this approach

## Experiment Log

| Approach | CV R² | LB | Notes |
|----------|-------|-----|-------|
| Baseline ConvNeXt | 0.76 | 0.56 | No pretraining |
| Multi-class pretrain | 0.7042 | ? | Pretraining hurt |
| Simple robust | 0.68 | 0.58 | Best LB so far |

## Next Steps
1. Try Option B (regression pretraining) if pretraining approach desired
2. Or focus on Option D (direct fine-tuning) with better augmentations
3. Consider ensemble with existing 0.58 LB model
