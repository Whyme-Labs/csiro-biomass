# CSIRO Biomass Prediction - Experiment Log

## Competition Info
- **Competition:** CSIRO Biomass Prediction
- **Metric:** Weighted R² in log space (higher is better)
- **Competition Status:** ✅ CONCLUDED (Jan 28, 2026)
- **Our best Public LB:** 0.72 (DINOv2 V17 3-Stream, DINOv3 V5)
- **Our Final Private LB:** 0.60
- **Winner's Score:** 0.69
- **Our Final Rank:** 588

### Leaderboard Score Summary (Best to Worst):
| Rank | Model | Public Score | CV Score | CV-LB Gap | Notes |
|------|-------|--------------|----------|-----------|-------|
| 1 | **DINOv3 V5 (fine-tuned)** | **0.72** | **0.8159** | 0.096 | **BEST CV!** Native DINOv3 aggregation |
| 1 | **DINOv2 V17 3-Stream** | **0.72** | 0.7941 | 0.074 | **BEST LB!** Variance-weighted fusion |
| 1 | V17 + Stream-TTA (±125px) | 0.72 | - | - | TTA didn't help, same as V17 |
| 2 | DINOv2 2-Stream V15 | 0.71 | 0.7957 | 0.086 | Triple Innovation |
| 2 | DINOv3 V2 (fine-tuned) | 0.71 | 0.8058 | 0.096 | High CV but worse LB |
| 4 | DINOv3 V3b (frozen) | 0.68 | 0.7756 | 0.096 | Frozen backbone hypothesis FAILED |
| 3 | DINOv2 V16 Split | 0.70 | **0.8014** | 0.10 | Best CV but worse LB |
| 3 | **Safe Blend V17+V13+V22c** | **0.70** | - | - | Blend hurt by weaker models |
| 3 | DINOv2 V25 SQRT 3-Stream | 0.69 | 0.7975 | 0.11 | Sqrt targets - didn't help |
| 3 | DINOv2 2-Stream V7 | 0.69 | 0.7721 | 0.08 | Unfreeze 4 layers + MSE |
| 4 | DINOv2 2-Stream V7b | 0.68 | 0.7816 | 0.10 | OVERFIT - GeM + deep head |
| 4 | DINOv2 2-Stream V13 | 0.65 | 0.7351 | 0.085 | View gating |
| 4 | DINOv2 V21/V21b | 0.68 | 0.7992 | 0.12 | Fused-only + metric loss |
| 4 | DINOv2 V22c | ~0.68-0.70 | 0.7825 | ~0.10 | VI/EM routing (inferred from blend) |
| 5 | DINOv2 2-Stream V3/V5 | 0.67 | 0.71 | 0.04 | Frozen backbone |
| 6 | DINOv2 V15d | 0.65 | 0.7192 | 0.07 | True attention (worse!) |
| 4 | SAM3 v12 + Constraints | 0.62 | ~0.74 | 0.12 | Constraints help +0.01 |
| 5 | SAM3 Spatial Attention v12 | 0.61 | ~0.74 | 0.13 | SAM3 masks help |
| 6 | Ensemble Swin-B + ConvNeXt-L | 0.58 | ? | ? | Model diversity helps |
| 6 | Simple Robust (ConvNeXt-Base) | 0.58 | ? | ? | Matches best with 1/3 params! |
| 7 | ConvNeXt-L 6ch 200ep | 0.57 | ? | ? | ConvNeXt generalizes well |
| 8 | ConvNeXt-Base 1000px | 0.56 | 0.76 | 0.20 | High CV but WORSE LB! |
| - | **ConvNeXt-L V15 Panorama** | - | **0.77** | - | Best ConvNeXt approach (single panorama) |
| - | ConvNeXt-L V16 Attn+Mass | - | 0.70 | - | Over-engineered, worse than V15 |
| - | ConvNeXt-L V17-lite | - | 0.59 | - | Multi-scale GAP, stopped early |
| - | ConvNeXt-L V18 Log | - | 0.71 | - | Log-space, bugs hurt performance |
| - | **ConvNeXt-L V18-sane** | - | **0.758** | - | V18 + bug fixes, matches V15 |
| - | ConvNeXt-L V21 Attn | - | 0.761 | - | Residual attention pooling |
| - | ConvNeXt-L V23 GeM | - | 0.7685 | - | GAP + GeM concat |
| - | **ConvNeXt-L V24 Blend** | **0.56** | **0.7735** | **0.21** | + Seam blend + Zoom jitter, **HUGE CV-LB GAP!** |
| - | ConvNeXt-L V25 TTA | - | 0.7695 | - | + GMP + State + LLRD + TTA (worse) |
| - | ConvNeXt-L V10-V14 (3-pass) | - | 0.70-0.73 | - | 3-pass loses cross-view reasoning |
| 8 | DA3 Depth 7ch | 0.56 | 0.75 | 0.19 | Depth doesn't help |
| 8 | Original VegIndex (Swin-B 6ch) | 0.56 | ? | ? | Baseline |
| 9 | Frozen DINOv2 + XGBoost | 0.55 | 0.52 | -0.03 | Simple model, small gap! |
| 10 | DINOv2 V4 (CPT backbone) | 0.51 | 0.60 | 0.09 | CPT hurts - task mismatch |
| ❌ | DINOv3 V10 (CPT+SFT) | - | 0.75 | - | DINO SSL CPT hurts - see analysis |
| ❌ | DINOv3 V6 SAT-493M | 0.61 | 0.749 | 0.14 | Satellite pretrain hurts - domain mismatch |
| ❌ | **DINOv3 Joint GrassClover** | **0.68** | **0.83** | **0.15** | **FAILED - GrassClover has 3-4x higher values, causes domain shift** |
| ❌ | DINOv3 V17 Joint | - | 0.67 | - | Joint training hurts CV (0.67 vs 0.82!) |
| ❌ | Stacking 4stream+V15b | 0.06 | ~0.82 | 0.76 | **FAILED** - architecture mismatch |
| - | SigLIP2-SO400M NaFlex | - | 0.7119 | - | 400M params, native aspect ratio |
| - | SigLIP2-Base NaFlex | - | 0.6630 | - | 86M params, native aspect ratio |

### CRITICAL INSIGHT (Jan 3, 2025):
**Random KFold CV is unreliable!** State leakage inflates CV scores by ~0.20+
- ConvNeXt 1000px: CV=0.76, LB=0.56 (0.20 gap!)
- **ConvNeXt V24: CV=0.7735, LB=0.56 (0.21 gap!)** ← Despite improvements, same LB!
- DINOv3 V5: CV=0.82, LB=0.72 (0.10 gap) ← **Self-supervised features generalize 2x better!**
- Frozen XGBoost: CV=0.52, LB=0.55 (-0.03 gap) ← Simpler models are more honest!

---

## 🚀 ROBUSTNESS & SCALE STRATEGY (Jan 18, 2025)

**Diagnosis:** We hit a "Kaggle Plateau" - strong single model (V17, 0.72 LB) but losing ground with fancy architectures and weak model blending.

### What's NOT Working
| Failed Approach | Why |
|-----------------|-----|
| Blending weak models (V13, V22c) | Dragged down V17 (0.72 → 0.70) |
| VI/EM Gating (V22c) | Signal too weak on 350 images |
| Date-Group CV (V23) | Same issue as State-GroupKFold |
| Progressive finetuning (V20) | Hurts convergence |

### NEW EXPERIMENTS (High ROI)

| Experiment | Script | Hypothesis | Status |
|------------|--------|------------|--------|
| **V25-Sqrt** | `train_dinov2_v25_sqrt.py` | Sqrt targets: better metric alignment than Raw MSE, more stable than Log MSE | ❌ CV=0.7975, LB=0.69 |
| **V26-HiRes** | `train_dinov2_v26_hires.py` | 770x770 resolution (55*14) helps distinguish Fescue vs Clover texture | ✅ CV=0.8029 |
| **V17-Ens** | `train_dinov2_v17_multiseed.py` | Averaging 5 seeds (42-46) reduces variance from small data | ✅ CV=0.79, LB=0.71 |
| **V27-VLM** | `train_vlm_features_v27.py` | Qwen3-VL semantic features + DINOv2 fusion | ❌ CV=0.506, not competitive |
| **V28-kNN** | `train_knn_retrieval_v28.py` | k-NN Retrieval-Augmented Regression | ❌ CV=0.6351 (Hybrid), not competitive |
| **V29-Dirichlet** | `train_dirichlet_v29.py` | Dirichlet composition + LogNormal total | ❌ CV=0.5059, not competitive |
| **V30-EnvCluster** | `train_env_clustering_v30.py` | Latent environment clustering (domain mixture) | ❌ CV=0.4855, not competitive |
| **V32-Density** | `train_dinov2_v32_density.py` | Spatial density maps (crowd counting style) | ❌ CV=0.7307, worse than V17 |
| **V24-Clf** | `train_classifier_gating_v24.py` | Binary classifier + gating for NSW zero-clover fix | ✅ AUC=0.93, gating gives +0.92 R² gain |
| **V17+V24 Gated** | `submission_v17_v24_gated.py` | Soft gating: pred × classifier_prob | ❌ LB=0.67 (worse than V17's 0.72!) |
| **DINOv3-ViT-L 3-Stream** | `train_dinov3_vitl_3stream.py` | Fair comparison: same params as DINOv2-L, Gram anchoring for dense features | ✅ CV=0.7829 |
| **DINOv3-V2 (fine-tuned)** | `train_dinov3_vitl_3stream_v2.py` | Fine-tune last 2 blocks like V17 | ✅ CV=0.8058, LB=0.71 |
| **DINOv3-V3b (frozen)** | `train_dinov3_vitl_3stream_v3b_enhanced.py` | Paper recommendation: frozen backbone + intermediate layers | ❌ CV=0.7756, LB=0.68 |
| **DINOv3-V5 (fine-tuned+native)** | `train_dinov3_vitl_3stream_v5_finetuned.py` | Best of V2 + V4: fine-tuned + native DINOv3 aggregation | ✅ **CV=0.8159**, LB=0.72 |
| **ConvNeXt-L V15 Panorama** | `train_convnext_v15_panorama.py` | Single 3:1 panorama input preserves cross-view reasoning | ✅ CV=0.77, best ConvNeXt |
| **ConvNeXt-L V16 Attn** | `train_convnext_v16_attn_total.py` | Attention pooling + mass-conserving head | ❌ CV=0.70, over-engineered |
| **ConvNeXt-L V17-lite** | `train_convnext_v17_lite.py` | Multi-scale GAP + V15 stability | ❌ CV≈0.59, stopped early |
| **ConvNeXt-L V18 Log** | `train_convnext_v18_log.py` | Log-space regression + low-complexity fixes | ❌ CV=0.71, bugs hurt perf |
| **ConvNeXt-L V18-sane** | `train_convnext_v18_sane.py` | V18 + bug fixes (crop center, softplus, V15 optim) | ✅ CV=0.758, matches V15 |
| **ConvNeXt-L V21 Attn** | `train_convnext_v21_attn.py` | Residual attention pooling: emb = GAP + α*AttnPool | ✅ CV=0.761 |
| **ConvNeXt-L V23 GeM** | `train_convnext_v23_gem.py` | GAP + GeM concat pooling: captures average + peaks | ✅ CV=0.7685 |
| **ConvNeXt-L V24 Blend** | `train_convnext_v24_blend.py` | + Seam blending + Zoom jitter + Extended resize | ⚠️ **CV=0.7735, LB=0.56 (0.21 gap!)** |
| ConvNeXt-L V25 TTA | `train_convnext_v25_tta.py` | + GMP + State embed + LLRD + TTA | ❌ CV=0.7695 (worse than V24) |
| **DINOv3-V10 CPT+SFT** | `cpt_dinov3_dino_ssl_modal.py` + `train_dinov3_v10_cpt_sft_modal.py` | DINO-style SSL CPT (NOT segmentation!) + LoRA/finetune | ❌ CV=0.75, worse than V5 (0.82) |
| **DINOv3-V6 SAT-493M** | `train_dinov3_vitl_3stream_v6_sat493m.py` | Satellite-pretrained DINOv3 (493M aerial images at 0.6m) | ❌ CV=0.749, LB=0.61 - domain mismatch |

---

## ❌ DINOv3 V10: Self-Supervised CPT + SFT (Jan 24, 2025) - FAILED

### Results Summary

| Approach | Best Fold 1 Val R² | vs V5 Baseline (0.8159) |
|----------|-------------------|-------------------------|
| CPT + LoRA SFT | 0.739 | **-0.077** ❌ |
| CPT + Fine-tune SFT | ~0.75 | **-0.066** ❌ |
| **V5 (no CPT, direct fine-tune)** | **0.816** | baseline |

**Verdict:** CPT with DINO SSL **does not help** and actually hurts performance.

### Why CPT Failed - Root Cause Analysis

#### 1. DINO Objective Destroys Biomass-Relevant Cues

DINO explicitly trains **invariances** to augmentations. But for biomass regression, these "invariant" features are actually **predictive**:
- **Color/brightness** → chlorophyll content, dryness
- **Texture sharpness** → canopy density, growth stage
- **Scale/context** → pasture structure

The CPT augmentations actively pushed the model to **ignore** these cues:
```python
ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1, p=0.8)  # BAD for biomass
GaussianBlur(p=0.5)  # Destroys texture signal
RandomResizedCrop(scale=(0.4, 1.0))  # Enforces scale invariance
```

**Direct fine-tuning wins** because it's free to exploit these cues; CPT preconditions the model against them.

#### 2. DINO is Batch-Size Sensitive; Our Setup is Too Noisy

DINO requires large effective batch sizes and careful recipes. Our setup:
- batch_size = 16
- Teacher sees only 2 global crops → effective batch = **32 samples**
- out_dim = **65536** prototypes

This combination produces extremely noisy gradients and can learn representations misaligned with regression needs.

#### 3. LoRA Layer Restriction Was Not Implemented (CPT)

The `lora_layers=8` config was **never used**. The code applied LoRA to **all blocks**:
```python
target_modules=["q_proj","k_proj","v_proj","o_proj"]  # Applied to ALL layers
# lora_layers=8 was ignored!
```

This increased drift risk substantially with the strong invariance objective.

#### 4. LayerNorm Updates Were Not Saved (CPT)

Training enabled params with `"norm"` in name:
```python
if "norm" in name.lower():  # Matches norm1, norm2, etc.
    param.requires_grad = True
```

But saving only kept `"layernorm"` keys:
```python
if "lora" in k.lower() or "layernorm" in k.lower()  # Misses norm1, norm2!
```

**Result:** Updated LN weights during CPT but saved with original norms → inconsistent checkpoint.

#### 5. SFT Was NOT Actually LoRA Training (Critical Bug!)

After loading CPT weights, the SFT script did:
```python
self.backbone = self.backbone.merge_and_unload()  # REMOVES all LoRA params!
```

After this, **no LoRA parameters exist**. The optimizer code then scans for `"lora"` in names:
```python
if "lora" in name.lower():
    lora_params.append(param)  # This list is EMPTY!
```

**What we thought:** Training LoRA at `lora_lr=5e-5`
**What actually happened:** Training full last-2-block weights at `layernorm_lr=1e-5`

This is a completely different regime and explains the performance gap.

#### 6. Partial LoRA State Loading Risk

The load logic manually matches keys:
```python
for key, value in cpt_lora.items():
    if key in backbone_state and backbone_state[key].shape == value.shape:
        backbone_state[key] = value
```

If key sets don't perfectly match, you can load **some** `lora_B` tensors but miss their paired `lora_A` tensors. Then `merge_and_unload()` bakes in garbage deltas.

#### 5. CSIRO Oversampling Caused Memorization

Stage B used `WeightedRandomSampler(replacement=True)` to achieve 40% CSIRO ratio. With CSIRO=350 and GrassClover=10K+, each CSIRO image was sampled **hundreds of times** over 10 epochs with heavy augmentations → "augmentation memorization" rather than generalizable domain shift.

### What NOT to Do (Lessons Learned)

| Anti-Pattern | Why It's Bad |
|--------------|--------------|
| Strong color/blur augmentations in CPT | Destroys regression-relevant signals |
| Small batch DINO training | Too noisy, representation won't align with task |
| LoRA on all layers without restriction | Too much drift from pretrained features |
| Inconsistent LayerNorm save/load | Creates broken checkpoints |
| Heavy replacement sampling | Causes memorization, not generalization |

### If You Still Want CPT (Future Work)

**Option 1: Clean CPT → LoRA-SFT (Recommended)**
```python
# Load CPT LoRA into PEFT model
self.backbone = get_peft_model(self.backbone, lora_config)
# Load peft state properly - DO NOT MERGE!

# Freeze base; keep LoRA trainable
for n, p in self.backbone.named_parameters():
    if "lora_" in n:
        p.requires_grad = True
    elif "norm" in n.lower():
        p.requires_grad = True  # optional
    else:
        p.requires_grad = False

# Optimizer groups:
# - LoRA LR: 3e-5 to 1e-4
# - LN LR: 1e-5 to 3e-5
# - Head LR: 3e-4 to 1e-3
```

**Option 2: CPT → Merge → Conservative Fine-tune**
- Load CPT state (MUST include norms via `"norm"` pattern)
- Merge LoRA into base
- Unfreeze last 1-2 blocks with **real fine-tune LR** (3e-6 to 3e-5)
- Keep head LR high (1e-3)

**Fix CPT Augmentations:**
- Remove blur entirely
- Reduce color jitter heavily (or disable brightness/hue)
- Use larger local crops (160px, not 96px)
- Consider no local crops at all

**Fix CPT Objective:**
- **MAE/iBOT-style masked image modeling** preserves low-level cues better than DINO distillation

**Fix Sampling:**
- Use PEFT's `save_pretrained`/`load_adapter` instead of manual key matching
- Two-loader interleaving instead of replacement sampling
- Lower CSIRO ratio (10-20%) to avoid memorization

### Conclusion

**CPT is NOT worth pursuing for this task.** V5's direct fine-tuning (0.8159 CV) remains the best approach for DINOv3. The domain gap analysis showed high separability (99.6%), but adapting with SSL creates worse representations for regression than the pretrained features.

### Files
- CPT script: `cpt_dinov3_dino_ssl_modal.py`
- SFT script: `train_dinov3_v10_cpt_sft_modal.py`
- Domain gap analysis: `analyze_domain_gap_modal.py`

---

## ❌ DINOv3 V6: Satellite-Pretrained SAT-493M (Jan 25, 2025) - FAILED

### Hypothesis

Try satellite-pretrained DINOv3 (`facebook/dinov3-vitl16-pretrain-sat493m`) instead of web-pretrained (`lvd1689m`). SAT-493M was trained on 493M satellite/aerial images at 0.6m resolution.

**Potential benefits:**
- Satellite imagery is aerial view → might match pasture drone/elevated photos better
- Trained on vegetation-heavy imagery (forests, agriculture, etc.)
- Same architecture as V5, just different pretrained weights

### Results

| Fold | Val R² |
|------|--------|
| 0 | 0.7528 |
| 1 | 0.7632 |
| 2 | 0.7689 |
| 3 | 0.7261 |
| 4 | 0.7354 |
| **Mean** | **0.7493** |

**LB Score: 0.61**

### Comparison

| Model | Pretrain Data | CV | LB | CV-LB Gap |
|-------|---------------|-----|-----|-----------|
| DINOv3 V5 (LVD-1689M) | 1.7B web images | **0.816** | **0.72** | 0.096 |
| DINOv3 V6 (SAT-493M) | 493M satellite images | 0.749 | 0.61 | 0.14 |

### Why Satellite Pretraining Hurt

1. **Domain mismatch:** SAT-493M trained on aerial/satellite imagery at 0.6m resolution (1 pixel = 0.6 meters). Competition images are ground-level pasture photos where 1 pixel ≈ 1mm. The scale difference is ~600×!

2. **Different visual features:** Satellite imagery captures:
   - Large-scale patterns (field boundaries, roads, forests)
   - Top-down textures (canopy structure from above)

   Pasture photos need:
   - Fine-grained plant textures (leaf shape, stem structure)
   - Ground-level perspective (grass blades, clover leaves)
   - Color variations at plant-part level

3. **Web images are more diverse:** LVD-1689M's 1.7B web images include:
   - Close-up plant photos
   - Ground-level nature photography
   - Various scales and perspectives

   This diversity provides better features for ground-level pasture regression.

### Conclusion

**Satellite pretraining does NOT transfer to ground-level pasture imagery.** The domain gap is too large despite both being "vegetation" images. Web-pretrained DINOv3 (V5) remains the best approach with 0.72 LB vs 0.61 for satellite-pretrained.

### Files
- Training script: `train_dinov3_vitl_3stream_v6_sat493m.py`
- Weights: Modal volume `biomass-data/dinov3_vitl_3stream_v6_sat493m_fold{0-4}.pth`
- Submission: `kaggle_kernel/submission_dinov3_v6_sat493m/`

---

## 🆕 DINOv3 ViT-L Experiment (Jan 20, 2025)

**Hypothesis:** DINOv3 ViT-L (300M params) may perform better than DINOv2-L because:
1. **Gram anchoring** preserves patch-level feature quality (+6 mIoU on segmentation over DINOv2)
2. **RoPE position embeddings** allow flexible resolution without retraining
3. **4 register tokens** reduce artifacts in patch features
4. **Trained on 1.7B images** (12x more data than DINOv2's 142M)

**Key Design Decisions:**
| Parameter | DINOv3 ViT-L | DINOv2-L V17 | Rationale |
|-----------|--------------|--------------|-----------|
| Model | `facebook/dinov3-vitl16-pretrain-lvd1689m` | `vit_large_patch14_dinov2.lvd142m` | Fair comparison (300M vs 304M params) |
| Patch size | 16 | 14 | DINOv3 uses patch 16 |
| Image size | 576×576 | 518×518 | 576/16=36 patches (close to 518/14=37) |
| Patches | 36×36 = 1296 | 37×37 = 1369 | Similar spatial resolution |
| Unfreeze layers | 2 | 4 | Conservative - DINOv3 features already high-quality |
| Backbone LR | 5e-6 | 1e-5 | Lower LR - preserve Gram-anchored features |
| Tokens to skip | 5 (1 CLS + 4 registers) | 1 (CLS only) | DINOv3 has register tokens |

**Previous DINOv3 Results (ViT-H+, 840M params):**
| Version | Model | CV Score | Notes |
|---------|-------|----------|-------|
| V14e | DINOv3 ViT-H+ (simple head) | 0.7508 | Best DINOv3 result |
| V14f | DINOv3 ViT-H+ (triple innovation) | 0.6800 | Complexity hurt |
| V17 Joint | DINOv3 3-stream | 0.6706 | Even worse |

**Why ViT-L instead of ViT-H+:**
- ViT-H+ (840M) may have been overfitting to small dataset
- ViT-L (300M) matches DINOv2-L parameter count for fair comparison
- Smaller model = more robust to limited data (350 images)

**Final Results:**
| Fold | R² Score |
|------|----------|
| 0 | 0.7873 |
| 1 | 0.7716 |
| 2 | **0.8197** |
| 3 | 0.7908 |
| 4 | 0.7452 |
| **Mean** | **0.7829** |

**Comparison to DINOv2 V17:** CV 0.7829 vs 0.7941 (slightly lower, but close)

**Conclusion:** DINOv3 ViT-L achieves competitive CV scores (~0.78) with the same architecture design as DINOv2 V17. The smaller model size (300M vs 840M ViT-H+) and conservative fine-tuning (2 layers, lower LR) resulted in better performance than our previous DINOv3 experiments. Worth submitting to see LB performance.

**Next Steps:**
1. Create submission script for DINOv3 ViT-L 3-stream
2. Submit to Kaggle to compare LB scores
3. If competitive, try ensembling with DINOv2 V17

**Sources:**
- [HuggingFace Model](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
- [DINOv3 Paper](https://arxiv.org/abs/2508.10104)
- [Lightly Blog Technical Comparison](https://www.lightly.ai/blog/dinov3)

---

## 🛑 DINOv2 PLATEAU ANALYSIS (Jan 20, 2025)

**Conclusion: We have exhausted DINOv2-based approaches. V17 (0.72 LB) represents the ceiling.**

### Summary of Failed Improvements Over V17 (0.72)

| Version | Approach | LB Score | Result |
|---------|----------|----------|--------|
| V17-Ens (5 seeds) | Multi-seed ensemble | 0.71 | ❌ Worse |
| V17+V24 Gated | Classifier soft gating | 0.67 | ❌ Much worse |
| V25-Sqrt | Sqrt target transform | 0.69 | ❌ Worse |
| V21/V21b | Metric-aligned loss | 0.68 | ❌ Worse |
| V22c | VI/EM routing | ~0.68 | ❌ Worse |
| V27-VLM | VLM features | - | ❌ CV=0.506 |
| V28-kNN | Retrieval augmented | - | ❌ CV=0.635 |
| V29-Dirichlet | Compositional model | - | ❌ CV=0.506 |
| V30-EnvCluster | Domain clustering | - | ❌ CV=0.486 |
| V32-Density | Spatial density maps | - | ❌ CV=0.731 |
| Safe Blend | V17+V13+V22c | 0.70 | ❌ Worse |

### What We Learned

1. **DINOv2 3-stream variance-weighted fusion is optimal** - V17's simple approach beats all fancy variants
2. **Multi-seed doesn't help** - 5 seeds averaged = 0.71 vs single seed = 0.72
3. **Gating/routing hurts** - Not enough signal in 350 images for learned gating
4. **Radical architecture changes fail** - Dirichlet, VLM, kNN, density maps all worse
5. **Blending weak models hurts** - Drags down strong model
6. **Target transforms don't help** - Sqrt, log, metric-aligned all worse than raw MSE

### Fundamental Limitations

1. **Data size:** 350 images is too small for complex learned routing/gating
2. **Domain shift:** NSW species distribution differs from other states
3. **CV-LB gap:** Random KFold leaks info, but GroupKFold is too strict
4. **DINOv2 ceiling:** Pretrained features capture most learnable signal

---

## 🔮 BRAINSTORM: What's Fundamentally Different? (Jan 20, 2025)

Since DINOv2 is exhausted, we need approaches that are **orthogonal** to vision transformer features.

### Ideas Worth Exploring

| Idea | Why Different | Effort | Potential |
|------|---------------|--------|-----------|
| **1. External Data** | More training signal | High | High |
| **2. Test-Time Adaptation (TTA++)** | Adapt to test distribution | Medium | Medium |
| **3. Pseudo-Labeling** | Expand training with V17 predictions | Medium | Medium |
| **4. True Ensemble Diversity** | ConvNeXt + Swin + DINOv2 (not variants) | Medium | High |
| **5. Study Competition Solutions** | Learn from similar Kaggle comps | Low | High |
| **6. Domain-Specific Pretrained** | Agriculture-specific backbones | Medium | Unknown |

### 1. External Data Sources
- **GrassClover dataset** - ❌ **FAILED** - See below
- **PlantCLEF** - Plant identification with biomass annotations
- **Google Open Images** - Grass/clover/pasture images for pretraining
- **Synthetic data** - Generate pasture images with known composition

#### ❌ GrassClover Joint Training Analysis (Jan 26, 2025)

**Experiment:** Train on combined CSIRO + GrassClover data
**Result:** CV=0.83 → **LB=0.68** (vs DINOv3 V5: CV=0.82, LB=0.72)

**Why it failed:**
1. **Data distribution mismatch**: GrassClover has **3-4x higher target values**
   - CSIRO: Dry_Green ~12.5g, Dry_Clover ~8.3g
   - GrassClover: Dry_Green ~43g, Dry_Clover ~25g
2. **Model learns inflated predictions** → predicts too high on CSIRO test data
3. **Single-fold submission** (fold 0 only) vs V5's 5-fold ensemble
4. **No sample weighting** to down-weight GrassClover during loss

**Lesson learned:** External data with different target distributions **hurts** generalization.
Must normalize targets or use sample weighting before joint training.

### 2. Test-Time Adaptation
- **TENT/MEMO** - Adapt LayerNorm/BN on test images
- **Self-training** - Use confident V17 predictions to fine-tune
- **Feature alignment** - Align test features to training distribution

### 3. Pseudo-Labeling Strategy
```
1. Use V17 to predict on test images
2. Select high-confidence predictions
3. Add to training set
4. Retrain model
5. Iterate
```
**Risk:** If V17 is systematically wrong on certain test patterns, this amplifies errors.

### 4. True Ensemble Diversity
Current approach: DINOv2 variants (V13, V17, V22c) - all similar features

**Better:** Combine fundamentally different architectures:
- DINOv2 V17 (ViT, self-supervised)
- ConvNeXt-L (CNN, supervised)
- Swin-B (hierarchical ViT)
- EfficientNet-V2 (NAS-designed CNN)

**Key insight:** Errors should be uncorrelated if architectures are different.

### 5. Similar Kaggle Competitions
Look at winning solutions from:
- **iWildCam** - Animal counting from camera traps
- **PlantPathology** - Plant disease from images
- **Herbarium** - Plant identification
- **Google Landmark** - Fine-grained visual recognition

Common winning patterns:
- Heavy augmentation (CutMix, MixUp, GridMask)
- Multi-scale training
- Model soup (average weights, not predictions)
- Large-scale pretraining transfer

### 6. Questions to Answer Before Next Experiment
1. **What's the leaderboard ceiling?** Is 0.72 competitive or far behind?
2. **What architectures haven't we tried?** EfficientNet, RegNet, NFNet?
3. **Is external data allowed?** Check competition rules
4. **What's the test distribution?** Can we infer from public LB feedback?

---

## 🧠 RADICAL IDEAS BACKLOG (Jan 19, 2025)

These ideas address fundamental limitations beyond standard CNN/ViT regression.

### 1. Dirichlet Composition + LogNormal Total (Structured Latent Model)
**Concept:** Components compete for space. Model the *structure* of the problem.

**Architecture:**
- Head A → μ, σ (Total biomass as LogNormal)
- Head B → log(α_g), log(α_d), log(α_c) (Dirichlet concentrations for proportions)
- Final: y_i = Total × (α_i / Σα)

**Loss:**
```
L = NLL_LogNormal(Total) + NLL_Dirichlet(proportions) + BCE_clover(zero-inflated)
```

**Hurdle for Clover:** Many images have zero clover → use zero-inflated Dirichlet:
- Bernoulli: z_c = P(clover > 0)
- If z_c=0: Dirichlet over (green, dead) only
- If z_c=1: Dirichlet over (green, dead, clover)

**Why:** Decouples "composition" (ratios) from "density" (total). Matches agronomist thinking.

### 2. Latent Environment Clustering (Domain Mixture Model)
**Concept:** Environment shift (site/season/camera/species) is the pain, not view routing.

**Strategy:**
1. Extract frozen DINO embeddings for all train images
2. Cluster into K≈6-12 "environments"
3. Train K small heads conditioned on environment ID (shared backbone)
4. At inference: predict environment via softmax gate (image-driven)

**Why:** Handles "unseen NSW-like regime" without metadata at test time.

### 3. VLM Feature Injection (World Knowledge) ← V27 IMPLEMENTING
**Concept:** VLMs (Qwen3-VL) know species semantically from training on image-text pairs.

**Strategy:**
1. Generate structured captions with Qwen3-VL for all images
2. Encode captions as features (species, density, clover presence, etc.)
3. Fuse: [DINOv2_features, VLM_features]
4. Train Ridge/XGBoost on fused features

**Why:** Bridges "Species Gap" - VLM identifies "trifoliate leaves" = CLOVER even when texture is ambiguous.

### 4. Pseudo-Segmentation as Intermediate Latent
**Concept:** Composition needs spatial cues. Get rough masks without labels.

**Strategy:**
- DINO patch embeddings + k-means (3-5 clusters), OR
- LAB/HSV clustering with vegetation-color priors

**Features:**
- Area fractions per cluster
- Texture stats within each cluster

Feed into Dirichlet model (Idea #1).

### 5. Retrieval-Augmented Regression (k-NN / Transductive)
**Concept:** With 350 images, non-parametric retrieval beats memorization.

**Strategy:**
1. Database: DINOv2 features + targets for all training data
2. Inference: Top-K neighbors by cosine similarity
3. Prediction: weighted average of neighbor targets

**Hybrid (Residual):**
```
Final = Model(x) + λ × (kNN(x) - Model(neighbor))
```

**Why:** Explicitly handles "NSW Catastrophe" - if test image looks like training outlier, use that directly.

### 6. Transductive Adaptation on Unlabeled Test
**Concept:** Adapt representation to test distribution without labels.

**Options:**
- **AdaBN/TENT:** Update BN/LayerNorm stats on test images
- **Self-distillation:** Teacher=frozen, Student=LoRA; minimize feature consistency across augmentations

**Why:** Low-label boost from adapting to target domain.

### 7. Latent Variable "State" Inference (VAE-style)
**Concept:** State explains 24% of variance. Infer it at test time.

**Architecture:**
- Encoder: Image → Latent z (state/location embedding)
- Auxiliary: z → Predict State (supervised)
- Decoder: z + Image_Features → Biomass

**Inference:** z captures lighting/soil/species-distribution, conditions regression.

**References:**
- [CSIRO Paper](https://arxiv.org/html/2510.22916v1)
- [DINOv2 Pseudo-Segmentation Notebook](https://www.kaggle.com/code/giovannyrodrguez/dinov2-pseudo-segmentation)

**V25-Sqrt Fold Results:**
| Fold | CV Score |
|------|----------|
| 0 | 0.8052 |
| 1 | 0.8020 |
| 2 | 0.7867 |
| 3 | 0.8365 |
| 4 | 0.7571 |
| **Mean** | **0.7975** |

Kaggle: https://www.kaggle.com/code/whymelabs/dinov2-v25-sqrt-3-stream

### Target Transformation Analysis
| Transform | Pros | Cons | Status |
|-----------|------|------|--------|
| Raw MSE | Good gradients | Over-focuses on massive biomass | V17 (0.72) ✅ |
| Log MSE | Metric-aligned | Unstable near zero | V18 (0.69) |
| Sqrt MSE | Balanced | Didn't help | V25 (0.69) ❌ |

### Resolution Analysis
| Resolution | Token Count | Downsample | Model |
|------------|-------------|------------|-------|
| 518x518 (37*14) | 1369 | 1.93x | V17 (0.72) |
| **770x770 (55*14)** | 3025 | 1.30x | V26 (training) |

---

## ⚠️ STRATEGIC PIVOT (Jan 17, 2025)

### The Bottleneck Has Shifted

**We've hit the point where model capacity/heads/tricks aren't the bottleneck anymore.**
The bottleneck is now: **generalization + evaluation mismatch**.

### What We Learned (Wasted GPU Hours)

| Experiment | Result | Lesson |
|------------|--------|--------|
| Progressive finetuning (V20) | -0.18 CV | **HURTS** - don't add LoRA mid-training |
| DINOv2-Giant (1.1B params) | -0.18 CV | **Model size doesn't help** |
| DINOv3 3-Stream | -0.08 CV | **Complexity hurts DINOv3** |
| Cross-attention variants | Overfit/NaN | **High-capacity glue overfits on small data** |

### The Path Forward (Maximum LB Gain per GPU-Hour)

**STOP:** Training new backbones, progressive finetuning, cross-stream attention

**DO:**

1. **Stacking/Blending (Highest ROI)**
   - Generate OOF predictions for V17, V15, V13, etc.
   - Train ridge/elastic-net blender in **log1p-space**
   - Expected gain: **+0.01 to +0.03 LB**

2. **Stream-TTA (Cheap Robustness)** ✅ IMPLEMENTED → SUBMITTED
   - Run V17 with multiple slice offsets (±125 pixel shifts)
   - Average predictions across shifted positions
   - No training required! Just inference-time augmentation
   - Script: `stream_tta_submission/submission.py`
   - Kaggle: https://www.kaggle.com/code/whymelabs/v17-3-stream-with-stream-tta-3-offsets

3. **Metric Alignment (CV→LB Gap Fix)**
   - Train targets as `log1p(y)` directly
   - Or compute loss on `log1p(pred_clamped)`
   - Competition uses weighted R² on log-transformed targets

4. **Auxiliary Heads (Regularization)**
   - Predict Height_Ave_cm, NDVI, Species, State from embeddings
   - **Never feed as inputs** (not available at test time)
   - Regularizes representations without leakage

### SOTA Panorama Handling (Reference)

For non-square images, there are 3 approaches:

| Approach | Example | Our Status |
|----------|---------|------------|
| Windowing/multi-crop | DINOv3 global + windows | ✅ V17 3-stream |
| Native aspect encoders | SigLIP2 NaFlex, NaViT | ⚠️ Underperforming |
| Aspect-preserving resize | 732×366 → ~1352 tokens | 🔄 To try |

**Token budget rule:** Keep `(W/patch) × (H/patch) ≈ 800-1400` tokens.

### Current Best Models for Stacking

| Model | LB | CV | Use For |
|-------|----|----|---------|
| **V17 3-Stream** | **0.72** | 0.7941 | **Anchor** |
| V15 2-Stream | 0.71 | 0.7957 | Diversity |
| V13 Gating | 0.68 | 0.7351 | Smallest CV-LB gap |
| SigLIP2-SO400M | - | 0.7119 | Different backbone family |

### ❌ Stacking Results (Jan 17, 2025) - FAILED

**Models Stacked:** V17 4-Stream + V15b 2-Stream
- **Kaggle:** https://www.kaggle.com/code/whymelabs/stacking-dinov2-4stream-dinov3-v15b-ridge-blend
- **LB Score:** 0.06 ❌ (FAILED - architecture mismatch)

**CV Results (looked promising):**
| Target | 4stream R² | v15b R² | Stacked R² | Gain |
|--------|-----------|---------|-----------|------|
| Clover | 0.799 | 0.629 | **0.820** | +0.021 |
| Dead | 0.574 | 0.481 | **0.583** | +0.009 |
| Green | 0.796 | 0.745 | **0.819** | +0.023 |

**Why It Failed:**
- DINOv3 V15b inference architecture didn't match training exactly
- Ridge coefficients (especially `green` intercept = -2.8) caused severe under-prediction
- HuggingFace backbone loading had subtle differences from Modal training

**Lesson Learned:** Ridge stacking is fragile - small architecture mismatches cause catastrophic failures. Simple averaging or just using the best single model is safer.

---

## Baseline Results

| Experiment | Model | Channels | Training Loss | Leaderboard | Notes |
|------------|-------|----------|---------------|-------------|-------|
| Original VegIndex | Swin-B | 6ch (RGB+ExG+VARI+GLI) | ~0.05 | **0.56** | Best so far |

---

## Failed/Worse Attempts

| Experiment | Model | Channels | Training Loss | Leaderboard | Why It Failed |
|------------|-------|----------|---------------|-------------|---------------|
| Swin-L 6ch v1 | Swin-L | 6ch | 0.58 | - | Wrong hyperparameters (LR=1e-4 too low) |
| Swin-B 10ch v1 | Swin-B | 10ch | 0.59 | - | Wrong hyperparameters (LR=1e-4 too low) |
| Swin-L 6ch v3 | Swin-L | 6ch | 0.0694 | - | Larger backbone didn't converge as well |
| Swin-B 10ch v2 | Swin-B | 10ch | 0.0514 | **0.55** | More channels = worse! Extra indices added noise |

---

## Key Learnings

### What Works:
1. **Dual Encoder (ConvNeXt + DINOv2)** - NEW BEST! 0.54 on leaderboard. Combining texture (ConvNeXt) + semantic (DINOv2) features
2. **ConvNeXt-L architecture** - Better generalization than Swin (0.57 vs 0.56)
3. **LR = 1e-3** (not 1e-4) - critical for convergence
4. **Differential LR:** backbone 0.01x, head 1x
5. **Warmup + cosine scheduler** - step-wise learning
6. **Mixed precision (AMP)** + gradient clipping
7. **Full data training** (no validation split for final model)
8. **Safe augmentations** (flips/rotations only, NO cropping for regression)
9. **Original 6ch formula** (RGB + ExG + VARI + GLI) - simple and effective
10. **TTA at inference** (8x augmentations) - helps predictions

### What Doesn't Work:
1. **RandomResizedCrop** - changes biomass amount, bad for regression
2. **More vegetation indices (10ch)** - adds noise, not signal
3. **Larger backbone (Swin-L)** - harder to train, didn't converge as well
4. **Low LR (1e-4)** - doesn't converge properly

---

## New Experiments (Dec 31, 2024)

### Architecture Experiments:
| Experiment | Model | Training Loss | Status | Notes |
|------------|-------|---------------|--------|-------|
| **Ensemble Swin-B + ConvNeXt-L** | Ensemble | - | **0.58** | **NEW BEST!** Model diversity helps |
| **ConvNeXt-L 6ch 400ep** | ConvNeXt-L | **0.0510** | TBD | Longer training helped! |
| ConvNeXt-L 6ch (200ep) | ConvNeXt-L | 0.0626 | 0.57 | Better generalization than Swin |
| ConvNeXt-XL 6ch | ConvNeXt-XL | 0.1283 | - | Larger model didn't help, worse convergence |
| Swin-B + Attention Pooling | Swin-B | Failed | Error | Code bug with absolute_pos_embed |

### Training Strategy Experiments:
| Experiment | Model | Training Loss | Status | Notes |
|------------|-------|---------------|--------|-------|
| Swin-B + SAM | Swin-B | 0.6341 | Failed | Converges too slowly (200 epochs) |
| Swin-B + MixUp/CutMix | Swin-B | 0.1751 | OK | Regularization adds noise for regression |

### Key Finding:
**ConvNeXt-L 6ch** achieved **0.57** on leaderboard (new best!) despite higher training loss (0.0626 vs ~0.05). This suggests ConvNeXt architecture generalizes better than Swin for this task.

---

## Next Steps

- [x] Submit ConvNeXt-L 6ch to Kaggle ✅ **0.57**
- [x] Ensemble Swin-B + ConvNeXt-L ✅ **0.58** (NEW BEST)
- [x] ConvNeXt-XL - 0.1283 (didn't help)
- [x] ConvNeXt-L 400ep - 0.0510 (pending LB test)

### VL-Inspired Architecture Experiments (Jan 1) - COMPLETED:
| Experiment | Model | Val Loss | Best Epoch | Leaderboard | Notes |
|------------|-------|----------|------------|-------------|-------|
| **Dual Encoder (ConvNeXt + DINOv2)** | ConvNeXt-B + DINOv2-B | **0.1655** | 82 | **0.54** ⭐⭐ | **NEW BEST!** Semantic + Texture fusion |
| **Higher Resolution (512x512)** | ConvNeXt-L | **0.1853** | 142 | TBD | High resolution helps significantly |
| Multi-Scale FPN Fusion | ConvNeXt + FPN | 0.5850 | 22 | - | Multi-scale attention fusion |
| SAM-Style Detail Encoder | ConvNeXt + DetailCNN | 0.5886 | 24 | - | Texture + Semantic fusion |

**KEY FINDINGS:**
1. **Dual Encoder (ConvNeXt + DINOv2)** achieves **0.54 on leaderboard** - NEW BEST! DINOv2's semantic features + ConvNeXt's texture features work extremely well together
2. **Higher resolution (512x512)** achieves val_loss 0.1853 - pending leaderboard test
3. Both approaches show ~3x better validation loss than baseline methods
4. FPN and Detail Encoder approaches performed similarly to baseline - the simple fusion didn't help as much

**COMPLETED:**
- [x] Create submission script for Dual Encoder model ✅
- [x] Create submission script for 512x512 model ✅
- [x] Test Dual Encoder on Kaggle leaderboard ✅ **0.54**
- [ ] Test 512x512 on Kaggle leaderboard

---

## Dual Encoder Full Data Training (Jan 1, 2025)

| Experiment | Model | Train Loss | Best Epoch | Leaderboard | Notes |
|------------|-------|------------|------------|-------------|-------|
| **Dual Encoder Full Data** | ConvNeXt-B + DINOv2-B | **0.0148** | 165 | **0.55** | Full data improved from 0.54 to 0.55! |
| Dual Encoder (with val split) | ConvNeXt-B + DINOv2-B | 0.0358 | 82 | 0.54 | Previous version with 80/20 split |

**HYPOTHESIS:** The previous Dual Encoder achieved 0.54 with validation split, which is lower than ensemble (0.58). By training on ALL data (like other successful models), we expect better generalization.

**SUBMITTED:** https://www.kaggle.com/code/whymelabs/biomass-dual-encoder-full-data

---

## Vegetation Attention (Jan 1, 2025) - COMPLETED

**Concept:** OCR-style attention - learn to focus on vegetation regions

| Experiment | Model | Train Loss | Best Epoch | Leaderboard | Notes |
|------------|-------|------------|------------|-------------|-------|
| Vegetation Attention | ConvNeXt-B + VegAttn | **0.0202** | ~200 | **0.54** | ExG attention prior didn't help |

---

## 🚀 Comprehensive Multi-Task Ensemble (Jan 2, 2025) - COMPLETED ✅

**BREAKTHROUGH DISCOVERY:** Training data has metadata we were ignoring!
- **Height_Ave_cm:** Correlates 0.65 with Dry_Green_g!
- **Pre_GSHH_NDVI:** Correlates 0.35 with Dry_Green_g
- **Species:** 15 different species types
- **State:** 4 Australian states (Tas, Vic, NSW, WA)

**Architecture:**
1. **Multi-Task Learning:** Predict Height, NDVI, Species from images (auxiliary tasks)
2. **FiLM Conditioning:** Use predicted metadata to condition biomass prediction
3. **Target-Specific Heads:** Separate heads for Green, Dead, Clover
4. **3-Model Ensemble:** ConvNeXt-L + EfficientNetV2-L + Swin-V2-B
5. **Log-Space Loss:** MSE on log1p transformed targets

| Model | Train Loss | Status | Notes |
|-------|------------|--------|-------|
| ConvNeXt-L Comprehensive | **0.0038** | ✅ Complete | Best performance! |
| EfficientNetV2-L Comprehensive | **0.0069** | ✅ Complete | Good convergence |
| Swin-V2-B Comprehensive | **0.0039** | ✅ Complete | Excellent convergence |

**SUBMITTED:** https://www.kaggle.com/code/whymelabs/biomass-comprehensive-ensemble

**Training Notes:**
- All 3 models achieved significantly lower training loss than any previous approach
- Multi-task learning (Height prediction auxiliary task) dramatically improved convergence
- Log-space loss helped with the skewed target distribution

**Architecture:**
- ConvNeXt-B backbone (features_only)
- Vegetation prior from ExG (Excess Green index)
- Learned attention refinement module
- Attention-weighted global pooling

**Key Idea:**
```
veg_prior = sigmoid(5 * ExG)  # ExG > 0 = vegetation
attention = learn_refine(features, veg_prior)
output = weighted_pool(features, attention)
```

**SUBMITTED:** https://www.kaggle.com/code/whymelabs/biomass-vegetation-attention

---

## Simple Robust Model (Jan 2, 2025) - MATCHES BEST! ✅

**Hypothesis:** Complex models overfit. Simpler model with strong regularization might generalize better.

**Architecture:**
- ConvNeXt-**Base** (88M params vs 200M+ for Large)
- 6-channel input (RGB + ExG + VARI + GLI)
- Strong dropout: 0.5 + 0.3
- Weight decay: 0.05 (5x higher than usual)
- Huber loss (robust to outliers)
- 5-fold CV with early stopping

| Metric | Value |
|--------|-------|
| 5-Fold CV (Huber) | 28.07 ± 3.21 |
| Training R² | **0.99** |
| **Leaderboard R²** | **0.58** |

**KEY INSIGHT:**
- Training R² = 0.99, LB R² = 0.58 → **41% generalization gap**
- Simpler model (88M) matches complex ensemble (200M+)
- We've hit a **ceiling at 0.58** - the problem is NOT model capacity

**To reach 0.80, we need:**
1. External data or better pretrained features
2. Domain adaptation techniques
3. Understanding what top competitors are doing differently

---

## Frozen Features (Jan 2, 2025) - 0.55 ❌

**Hypothesis:** Fine-tuning backbone causes overfitting. Use frozen DINOv2 + simple regressor.

**Architecture:**
- Frozen DINOv2-Base as feature extractor (768-dim features)
- No fine-tuning of backbone at all
- Ridge Regression and XGBoost trained on extracted features
- 8x TTA at inference

| Metric | Ridge | XGBoost |
|--------|-------|---------|
| CV Weighted R² | 0.352 | **0.521** |
| **Leaderboard** | - | **0.55** |

**RESULT:** 0.55 - Same as weighted log, worse than fine-tuned (0.58)

**Key Insight:** Frozen features didn't help. Some fine-tuning IS beneficial - the issue isn't backbone overfitting. The 0.58 ceiling seems to be a data/domain gap issue, not a model issue.

---

## Hyperparameters Reference (Working Config)

```python
IMAGE_SIZE = 384
BATCH_SIZE = 12  # Swin-B
NUM_EPOCHS = 200
LR = 1e-3
BACKBONE_LR_MULT = 0.01
WEIGHT_DECAY = 0.01
NUM_CHANNELS = 6

# Augmentations (safe for regression)
train_transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.OneOf([
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20),
    ], p=0.3),
])

# Scheduler: Warmup (5 epochs) + Cosine Annealing
# Optimizer: AdamW with differential LR
# Loss: Weighted MSE on log1p transformed targets
```

---

## Vegetation Index Formulas

### 6-Channel (Working):
- R, G, B (normalized RGB)
- ExG = 2*G - R - B (Excess Green)
- VARI = (G-R)/(G+R-B) (Visible Atmospherically Resistant Index)
- GLI = (2*G-R-B)/(2*G+R+B) (Green Leaf Index)

### 10-Channel (Didn't Help):
- All 6 above, plus:
- RGBVI = (G²-R*B)/(G²+R*B)
- NGRDI = (G-R)/(G+R)
- TGI = G - 0.39*R - 0.61*B
- ExGR = ExG - 1.4*(R-G)

---

## ConvNeXt-Base 1000px High Resolution (Jan 3, 2025)

**Hypothesis:** Higher resolution (1000px vs 384px) captures more detail for biomass estimation.

| Metric | Value |
|--------|-------|
| 5-Fold Random CV | **0.76** |
| Leaderboard | **0.56** |
| CV-LB Gap | **0.20** (worse than 0.58!) |

**RESULT:** Despite excellent CV, LB score dropped from 0.58 to 0.56!

---

## ROOT CAUSE ANALYSIS: CV-LB Gap (Jan 3, 2025) - CRITICAL FINDING!

### The Problem: Random KFold Causes State Leakage

Training data has 4 Australian states with different biomass distributions:

| State | Images | Mean Dry_Total | Std |
|-------|--------|----------------|-----|
| NSW | 75 | 70.9g | 35.6 |
| Vic | 112 | 42.7g | 20.9 |
| Tas | 138 | 36.8g | 20.7 |
| WA | 32 | 31.4g | 19.6 |

**State alone explains 24% of target variance!**

### Evidence of Leakage

| CV Method | R² Score | Notes |
|-----------|----------|-------|
| Random KFold | 0.76 | All 4 states in every fold (100% overlap) |
| Leave-One-State-Out | ~0.04 | Realistic estimate (metadata only) |
| **Gap from leakage** | **0.72** | Massive inflation! |

### Why This Happens:
1. Random KFold puts all 4 states in both train AND validation sets
2. Model learns state-specific patterns (soil color, lighting, vegetation types)
3. CV score is inflated because validation sees same states as training
4. Hidden test has different state/location distribution → poor LB score

### Proof (with just NDVI + Height features):
```
Random KFold R²:        0.33
Leave-One-State-Out R²: 0.04
Gap:                    0.29 (from state leakage alone!)
```

### Solution: Use GroupKFold by State
```python
from sklearn.model_selection import GroupKFold

groups = images_df['State'].values
gkfold = GroupKFold(n_splits=4)  # 4 states = 4 folds

for fold, (train_idx, val_idx) in enumerate(gkfold.split(images, groups=groups)):
    # Validation set has ONE state never seen in training
    pass
```

### Expected Outcome:
- GroupKFold CV should be ~0.55-0.60
- This matches actual LB performance (0.56-0.58)
- CV-LB gap should shrink to <0.05

---

## Updated Best Scores Summary

| Model | CV Method | CV Score | LB Score | Gap |
|-------|-----------|----------|----------|-----|
| Ensemble Swin-B + ConvNeXt-L | Random | ? | **0.58** | ? |
| Simple Robust ConvNeXt-Base | Random | ? | **0.58** | ? |
| ConvNeXt-L 6ch 200ep | Random | ? | 0.57 | ? |
| ConvNeXt-Base 1000px | Random | 0.76 | 0.56 | 0.20 |
| Frozen DINOv2 + XGBoost | Random | 0.52 | 0.55 | -0.03 |

**Key Insight:** Simpler models (XGBoost, Ridge) have smaller CV-LB gap because they can't overfit as much to state-specific patterns!

---

## What We Overlooked (Jan 3, 2025 Review)

### 1. CV Strategy Was Fundamentally Flawed
- **All experiments used Random KFold**, which leaks state information
- CV scores were systematically inflated by ~0.20
- This explains why "better" CV models sometimes had worse LB scores

### 2. ConvNeXt 1000px vs Simple Robust Comparison
| Feature | Simple Robust (0.58 LB) | ConvNeXt 1000px (0.56 LB) |
|---------|------------------------|---------------------------|
| Resolution | 384px | 1000px |
| Channels | 6 (RGB+VegIndex) | 3 (RGB only) |
| TTA | 8x | None |
| CV Score | ? | 0.76 |

**Lesson:** Higher resolution + simpler input = more overfitting, not better generalization.

### 3. Missing LB Results
The following were trained but LB results not recorded:
- [ ] Comprehensive Multi-Task Ensemble (ConvNeXt-L + EfficientNetV2-L + Swin-V2-B)
- [ ] ConvNeXt-L 512px

### 4. Key Patterns Across Experiments
| Model Type | Typical CV | Typical LB | Gap |
|------------|------------|------------|-----|
| Complex CNN fine-tuned | 0.70-0.80 | 0.54-0.58 | 0.15-0.25 |
| Simple frozen features | 0.50-0.55 | 0.54-0.55 | ~0 |
| Ensembles | ? | 0.57-0.58 | ? |

**Observation:** Simpler models have smaller CV-LB gap, suggesting complex models overfit more.

### 5. Comprehensive Multi-Task - Status Unknown
The multi-task model predicted auxiliary targets (Height, NDVI, Species) and achieved very low train loss (0.0038-0.0069). But we don't have the LB score recorded!

Was it submitted? If so, what was the result?

---

## Next Steps (Jan 2025)

- [ ] Train with GroupKFold by State to get realistic CV estimate
- [ ] Compare CV-LB gap with grouped vs random CV
- [ ] Try domain adaptation techniques to be state-agnostic
- [ ] Ensemble models trained on different state holdouts
- [ ] Re-test Simple Robust with vegetation indices + GroupKFold
- [ ] Check if Comprehensive Multi-Task was submitted and record LB
- [ ] Try ConvNeXt-Base 384px 6ch with GroupKFold (match Simple Robust config)

---

## Deep Dive Analysis (Jan 3, 2025)

### Species-State Confounding

**Critical finding:** 12 out of 15 species are state-specific!
- NSW only: Lucerne (22), Fescue (28), Fescue_CrumbWeed (10), Phalaris (8)
- Vic only: Phalaris_Clover (42), Mixed (2), + 4 more
- Tas only: WhiteClover (10)
- WA only: SubcloverDalkeith (3), SubcloverLosa (5)

**Variance explained:**
| Factor | R² |
|--------|-----|
| State | 23.7% |
| Species | 35.7% |
| Month | 26.8% |
| State+Species | 38.8% |

### Why Simple Robust (0.58) > ConvNeXt 1000px (0.56)

| Factor | Simple Robust | ConvNeXt 1000px |
|--------|--------------|-----------------|
| Resolution | 384px | 1000px |
| Channels | 6ch (RGB+VegIndex) | 3ch RGB |
| TTA | 8x | None |
| Domain knowledge | Yes (ExG, VARI, GLI) | No |

**Key insight:** Vegetation indices (ExG, VARI, GLI) are physics-based and MORE state-agnostic than raw pixels!

### Research Paper Insights (arxiv.org/abs/2510.22916)

- Dataset from 19 locations across 4 states
- Diverse camera systems (iPhone, Canon, Nikon, Sony, HTC)
- **Metadata deliberately excluded from test** to simulate real deployment
- No baseline results provided - competition designed to find best approach

### Recommended Approach

1. **Use vegetation indices** - They're domain-invariant
2. **Lower resolution (384px)** - Less state-specific detail
3. **Heavy TTA (8x)** - Reduce variance
4. **GroupKFold by State** - Realistic CV
5. **Ensemble frozen + fine-tuned** - Best of both worlds

---

## ABLATION STUDY RESULTS (Jan 3, 2025) - COMPLETED

### Key Finding: Frozen Features CANNOT Generalize Across States!

Using ConvNeXt-Base frozen features + Ridge regression to test different factors:

### Ablation 1: RGB (3ch) vs Vegetation Indices (6ch)

| Channels | Random KFold | GroupKFold | Gap |
|----------|--------------|------------|-----|
| 3ch RGB | -0.27 | **-3.18** | 2.91 |
| 6ch VegIdx | -0.38 | **-3.30** | 2.92 |

**Result:** Vegetation indices don't help when using frozen features. Both completely fail with GroupKFold (negative R²).

### Ablation 2: Resolution Comparison (with 6ch, GroupKFold)

| Resolution | GroupKFold R² | Std Dev |
|------------|---------------|---------|
| 384px | -3.30 | ±3.37 |
| 512px | -3.56 | ±3.22 |
| 768px | -3.21 | ±3.21 |

**Result:** Resolution doesn't matter - all frozen feature approaches fail with GroupKFold.

### Critical Insight

The ~3.0 gap between Random and GroupKFold confirms:
1. **Frozen features encode strong state-specific patterns** that don't generalize
2. **Random KFold massively inflates CV** by leaking state information
3. **Fine-tuning is REQUIRED** to learn state-agnostic representations

### Comparison: Frozen vs Fine-tuned

| Approach | Random KFold | GroupKFold | Gap |
|----------|--------------|------------|-----|
| Frozen Features + Ridge | -0.27 to -0.38 | -3.2 to -3.6 | ~3.0 |
| Fine-tuned CNN (expected) | ~0.76 | **~0.5-0.6** | 0.2 |

**Fine-tuning can learn to generalize across states, frozen features cannot!**

---

## GroupKFold Fine-tuning Training (Jan 3, 2025) - COMPLETED

Training ConvNeXt-Base with GroupKFold by State (4 folds = 4 states).

### Final Results:

| Fold | Holdout State | Train States | Best Val R² | Epochs |
|------|---------------|--------------|-------------|--------|
| 1 | Tasmania (138 img) | NSW, Vic, WA | **0.36** | 23 |
| 2 | Victoria (112 img) | NSW, Tas, WA | **0.51** | 14 |
| 3 | NSW (75 img) | Tas, Vic, WA | **-5.97** | 10 |
| 4 | WA (32 img) | NSW, Tas, Vic | **0.30** | 20 |
| **Mean** | - | - | **-1.20 ± 2.76** | - |

### Critical Finding: NSW is Unpredictable!

**NSW fold completely failed** - the model trained on Tas/Vic/WA cannot predict NSW at all!

Per-target breakdown for NSW fold:
| Target | R² | Issue |
|--------|-----|-------|
| Clover | **-83.02** | Catastrophic! |
| Green | -4.21 | Very bad |
| Dead | 0.20 | Only target that works |
| Total | -0.11 | Bad |

**Root cause:** NSW has unique species (Lucerne, Fescue, Phalaris) that don't exist in other states.

### Excluding NSW (3-fold avg):
(0.36 + 0.51 + 0.30) / 3 = **0.39** - Closer to reality but still below LB

### Updated CV Strategy Understanding:

| CV Method | Score | Comparison to LB (0.56) |
|-----------|-------|-------------------------|
| Random KFold | 0.76 | +0.20 too optimistic |
| GroupKFold by State | -1.20 | -1.76 too pessimistic |
| GroupKFold excl NSW | 0.39 | -0.17 closer |
| Actual LB | 0.56 | Ground truth |

**Conclusion:** GroupKFold by state is TOO strict because:
1. NSW has catastrophic species mismatch (unique species)
2. Test set likely has PARTIAL state overlap, not complete holdout
3. Reality is between Random KFold and full GroupKFold

### What This Means:

1. **NSW is the hard case** - Species unique to NSW (Lucerne, Fescue) can't be predicted
2. **Vic is most predictable** - 0.51 R² when trained on other states
3. **Test set structure unknown** - Probably has some location overlap

### Recommendations:
1. **Use stratified CV by species** - More predictive than state
2. **Ensemble diverse models** - Models trained on different state subsets
3. **Focus on Total target** - It's most predictable (0.5 weight)
4. **Accept the ceiling** - Species mismatch creates hard limit

---

## NSW Species Analysis (Jan 3, 2025) - ROOT CAUSE IDENTIFIED

### Why NSW Failed: Species Mismatch

**91% of NSW images are NSW-only species!**

| NSW-Only Species | Images | % of NSW | Mean Total |
|------------------|--------|----------|------------|
| Fescue | 28 | 37% | 86.3g |
| Lucerne | 22 | 29% | 54.7g |
| Fescue_CrumbWeed | 10 | 13% | 46.5g |
| Phalaris | 8 | 11% | 100.3g |
| **Total NSW-only** | **68** | **91%** | - |
| Ryegrass (shared) | 7 | 9% | - |

**When NSW is held out, 91% of validation images have species NEVER seen in training!**

### The Clover Catastrophe (-83 R²)

| State | Mean Clover | % with Clover |
|-------|-------------|---------------|
| WA | 22.09g | 88% |
| Vic | 7.11g | 88% |
| Tas | 6.24g | 69% |
| **NSW** | **0.13g** | **1%** |

**Model trained on Tas/Vic/WA learns:** "green grass → predict ~8g clover"
**But NSW reality:** Almost ZERO clover (Fescue, Lucerne, Phalaris have none!)

**Result:** Model predicts 8g when actual is 0g → R² = -83

### Biomass Proportions are Completely Different

| State | Green/Total | Dead/Total | Clover/Total |
|-------|-------------|------------|--------------|
| NSW | 80% | 20% | **0%** |
| Tas | 42% | 41% | 17% |
| Vic | 59% | 26% | 15% |
| WA | 27% | **0%** | **73%** |

**NSW and WA are polar opposites!** NSW has no clover, WA is mostly clover.

---

## Generalizable Model Design (Jan 3, 2025)

### The Problem: Species Shortcuts

The model learns shortcuts like:
- "Ryegrass → predict some clover" (because Ryegrass_Clover is common)
- "Green grass → predict ~8g clover" (training average)

Instead of visual features:
- "Trifoliate leaves visible → clover present"
- "No clover leaves → predict 0g clover"

### Solution: Clover Gating

**Key Innovation:** Force model to learn visual clover features

```python
# Two-stage clover prediction
clover_logit = presence_head(features)      # Is clover visually present?
clover_amount = amount_head(features)       # How much clover?
clover_gate = sigmoid(clover_logit)         # P(clover present)
clover = clover_gate * relu(clover_amount)  # GATED output
```

**Why this works:**
- If no clover features visible → gate ≈ 0 → predict 0g
- Forces model to learn visual clover patterns (trifoliate leaves)
- Prevents "always predict training average" shortcut

### Architecture

```
Input (384x384x6) → ConvNeXt-Base Backbone → Features
                                              ↓
                    ┌─────────────────────────┼─────────────────────────┐
                    ↓                         ↓                         ↓
              Head A: Total            Head B: Dead           Head C: Clover
              (direct predict)        (direct predict)      (gated: presence × amount)
                    ↓                         ↓                         ↓
              pred_total              pred_dead               pred_clover
                                              ↓
                    └─────────────────────────┼─────────────────────────┘
                                              ↓
                                    Derived: GDM = Total - Dead
                                             Green = GDM - Clover
```

### Training Strategy

1. **6-channel input:** RGB + ExG + VARI + GLI (physics-based features)
2. **GroupKFold validation:** Select models that generalize, not overfit
3. **Loss weighting:**
   - Total: 0.5 (most generalizable, highest competition weight)
   - Dead: 0.2
   - Clover presence (BCE): 0.15
   - Clover amount (Huber): 0.15

### Expected Outcome

If clover gating works:
- NSW fold should improve from -5.97 to positive R²
- Model should recognize "no clover leaves" even on Fescue/Lucerne
- Overall grouped CV should improve significantly

---

## Generalizable Model Results (Jan 4, 2025) - GATING DID NOT HELP

### Results Comparison

| Fold | State | Previous (Simple) | Gated Model | Change |
|------|-------|-------------------|-------------|--------|
| 1 | Tas | **0.36** | -0.30 | worse |
| 2 | Vic | **0.51** | 0.12 | worse |
| 3 | NSW | -5.97 | **-5.11** | slightly better |
| 4 | WA | **0.30** | 0.05 | worse |
| **Mean** | - | -1.20 | -1.31 | worse |
| **Excl NSW** | - | **0.39** | -0.04 | much worse |

### Why Gating Failed

The clover gate learned **training distribution, not visual features**:

| Fold | Train Clover % | Gate Pred % | Actual Val % | Problem |
|------|----------------|-------------|--------------|---------|
| NSW holdout | 71% | 84% | 1% | Over-predicts |
| Vic holdout | 43% | 16% | 86% | Under-predicts |
| Tas holdout | 56% | 12% | 57% | Under-predicts |
| WA holdout | 54% | 72% | 81% | Close |

**The gate just mimics training frequency!** It's not learning visual clover features.

### Root Cause: Resolution Too Low

At 384px, the model **cannot visually distinguish clover from other green vegetation**.

Clover has trifoliate leaves (~1-3cm) that at 384px are only:
- If image covers 1m² plot: each pixel ≈ 2.6mm
- Trifoliate leaves would be ~4-12 pixels
- Too small for reliable detection!

### Key Insight

**The problem is not model architecture - it's a fundamental data limitation:**

1. **Species are state-specific** (91% of NSW is NSW-only species)
2. **Clover is impossible to distinguish** at current resolution
3. **No amount of clever architecture can fix missing visual information**

### What WOULD Help

1. **Higher resolution** (1000px+) to see trifoliate leaf structure
2. **Multi-spectral data** (NIR bands distinguish clover from grass)
3. **More diverse training data** with overlapping species across states
4. **Accept the ceiling** - some generalization limits are fundamental

### Revised Strategy

Since we can't fix the clover detection problem at this resolution:

1. **Focus on Total prediction** (weight=0.5) - most generalizable
2. **Use metadata hints** if available in test (Height, NDVI)
3. **Accept that NSW-like regions will be hard**
4. **Ensemble models** trained on different subsets for robustness

---

## PlantCLEF Pretrained Model (Jan 4, 2025) - WORSE THAN IMAGENET

### Hypothesis
Plant-specific pretrained model (DINOv2 ViT-Base/14 trained on 1.4M PlantCLEF plant images) should provide better plant features than ImageNet-pretrained ConvNeXt.

### Model Details
- **Backbone:** ViT-Base/14 with register tokens (reg4)
- **Weights:** `vit_base_patch14_reg4_dinov2_lvd142m_pc24_onlyclassifier_then_all.safetensors`
- **Source:** HuggingFace `vincent-espitalier/dino-v2-reg4-with-plantclef2024-weights`
- **Resolution:** 518px (native DINOv2 resolution)
- **Feature dim:** 768
- **Predicts:** Total, GDM, Green (derives Dead and Clover)

### Results Comparison

| Fold | State | ConvNeXt-Base (ImageNet) | PlantCLEF (ViT-B/14) | Difference |
|------|-------|--------------------------|----------------------|------------|
| 1 | Tas | **0.36** | -0.03 | -0.39 worse |
| 2 | Vic | **0.51** | 0.14 | -0.37 worse |
| 3 | NSW | -5.97 | -6.20 | -0.23 worse |
| 4 | WA | **0.30** | 0.15 | -0.15 worse |
| **Mean** | - | **-1.20 ± 2.76** | **-1.48 ± 2.72** | -0.28 worse |

### Why PlantCLEF Performed WORSE

**Surprising result!** Plant-specific pretrained features performed worse than ImageNet pretrained ConvNeXt. Possible reasons:

1. **Architecture mismatch:** ViT may not be as good as ConvNeXt for dense biomass estimation
   - ConvNeXt has stronger local feature extraction
   - ViT's global attention may miss fine-grained density patterns

2. **Task mismatch:** PlantCLEF is pretrained for **species classification**, not biomass estimation
   - Species ID requires discriminating between plant types
   - Biomass needs to estimate plant density and health
   - Different visual features needed

3. **Domain gap:** PlantCLEF training data (mainly European/global flora) may be quite different from Australian pasture plants
   - Ryegrass, Fescue, Lucerne have specific visual patterns
   - PlantCLEF may not have these species

4. **Resolution trade-off:** PlantCLEF uses 518px but our baseline used 384px
   - Higher resolution doesn't help if features don't match

### Key Insight

**Agricultural pretrained models are NOT automatically better!** The pretraining task must match:
- Species classification ≠ Biomass estimation
- ImageNet features may actually be more general-purpose

### Next Experiments to Consider

1. ~~**DANN (Domain Adversarial Neural Networks):** Learn state-invariant features through adversarial training~~ ✅ Tested - didn't help
2. **Segment-then-predict:** Use segmentation to isolate vegetation regions
3. **Accept the ceiling:** The 0.58 LB barrier may be data-limited, not model-limited

---

## DANN - Domain Adversarial Neural Network (Jan 4, 2025) - DID NOT HELP

### Hypothesis
Using gradient reversal to learn state-invariant features should help generalize across states.

### Architecture
```
Input → ConvNeXt-Base Backbone → Features (1024-dim)
                                    ↓
              ┌─────────────────────┴─────────────────────┐
              ↓                                           ↓
        Biomass Head                          Gradient Reversal Layer (GRL)
        (predict biomass)                            ↓
              ↓                               Domain Classifier
        biomass_loss                          (predict state)
                                                    ↓
                                              domain_loss (adversarial)
```

The GRL flips gradients during backpropagation, forcing the backbone to learn features that:
1. Can predict biomass accurately
2. Cannot predict which state an image is from

### Training Details
- Lambda (λ) scheduling: 0 → 1 over training (curriculum learning)
- Domain loss weight: 0.1
- 50 epochs max, patience=12

### Results Comparison

| Fold | State | ConvNeXt (Baseline) | DANN | Difference |
|------|-------|---------------------|------|------------|
| 1 | Tas | **0.36** | 0.31 | -0.05 worse |
| 2 | Vic | **0.51** | 0.29 | -0.22 worse |
| 3 | NSW | -5.97 | -6.68 | -0.71 worse |
| 4 | WA | 0.30 | **0.45** | +0.15 better |
| **Mean** | - | **-1.20 ± 2.76** | **-1.41 ± 3.04** | -0.21 worse |

### Key Observations

1. **WA improved significantly** (0.30 → 0.45) - DANN helped here!
2. **All other states got worse**, especially Vic (0.51 → 0.29)
3. **NSW still catastrophically bad** (-6.68)
4. **Domain classifier achieved 99%+ accuracy** - features are too state-specific to hide

### Why DANN Failed

1. **State features are too strong:** The domain classifier easily achieved 99% accuracy, meaning state-specific patterns are very prominent in the images (soil color, lighting, vegetation types)

2. **NSW is fundamentally different:** 91% of NSW images have species that don't exist in other states. No amount of adversarial training can bridge this gap.

3. **Removing state info hurts performance:** For states where species overlap (Vic, Tas), state-specific features might actually be useful. DANN removed them, hurting performance.

4. **Zero-sum game lost:** The gradient reversal tries to confuse the domain classifier, but when domain differences are too strong, it just adds noise to the features.

### Key Insight

**DANN works when domains are similar but shifted. It fails when domains are fundamentally different.**

NSW's unique species (Lucerne, Fescue, Phalaris) create a domain gap that cannot be bridged by adversarial training. The visual features of these plants are different, and hiding state information doesn't help predict their biomass.

### Comparison Summary

| Approach | Mean Grouped CV | vs Baseline |
|----------|-----------------|-------------|
| ConvNeXt-Base (baseline) | **-1.20** | - |
| PlantCLEF Pretrained | -1.48 | -0.28 worse |
| DANN | -1.41 | -0.21 worse |
| Gated Clover | -1.31 | -0.11 worse |

**None of the domain adaptation approaches improved on the simple baseline.**

### What This Means

The 0.58 LB ceiling is likely a **data limitation**, not a model limitation:
1. **Species-state confounding** is too strong
2. **NSW has unique visual patterns** that can't be learned from other states
3. **Test set structure is unknown** - may have partial state overlap

### Remaining Options

1. **Higher resolution** (1000px+) to distinguish clover leaves
2. **Ensemble diverse models** trained on different state subsets
3. **Focus on test set structure** - understand what makes test different from train
4. **Accept the ceiling** - 0.58 may be close to optimal for this data

---

## SAM 3 Concept Masks (Jan 4, 2025) - BEST DOMAIN ADAPTATION SO FAR!

**Hypothesis:** Meta's SAM 3 (Segment Anything Model 3) can generate text-prompted segmentation masks for "grass", "clover", and "dead vegetation". These semantic masks should be state-agnostic and help with cross-domain generalization.

### Architecture

- **SAM 3** (3.2GB model) with text prompts:
  - "green grass" → grass mask
  - "clover plant" → clover mask
  - "dead brown vegetation" → dead mask
- **6-channel input:** RGB (3ch) + SAM3 masks (3ch)
- **ConvNeXt-Base backbone** with 6 input channels
- **GroupKFold by State** for evaluation

### Results

| Fold | State | ConvNeXt (Baseline) | SAM 3 | Difference |
|------|-------|---------------------|-------|------------|
| 1 | Tas | 0.36 | 0.29 | -0.07 |
| 2 | Vic | 0.51 | 0.26 | -0.25 |
| 3 | **NSW** | **-5.97** | **-3.55** | **+2.42 ✅** |
| 4 | **WA** | 0.30 | **0.40** | **+0.10 ✅** |
| **Mean** | - | **-1.20** | **-0.65** | **+0.55 ✅** |

### Key Findings

1. **NSW improved dramatically** (-5.97 → -3.55) - SAM3 masks help!
2. **WA also improved** (0.30 → 0.40) - Better cross-domain generalization
3. **Tas/Vic got worse** - Masks may add noise where RGB alone worked well
4. **Overall mean improved by 0.55** - Best domain adaptation result so far!

### Why SAM 3 Helped NSW

- NSW has **91% unique species** (Lucerne, Fescue, Phalaris) not seen in training
- SAM3 text prompts ("grass", "clover", "dead") are **species-agnostic**
- The model learns from semantic masks that generalize across species
- This is exactly what was needed for the confounded NSW fold

### Comparison Summary (Updated)

| Approach | Mean Grouped CV | vs Baseline |
|----------|-----------------|-------------|
| **SAM 3 Concept Masks** | **-0.65** | **+0.55 better ✅** |
| ConvNeXt-Base (baseline) | -1.20 | - |
| Gated Clover | -1.31 | -0.11 worse |
| DANN | -1.41 | -0.21 worse |
| PlantCLEF Pretrained | -1.48 | -0.28 worse |

**SAM 3 is the first approach to improve on the baseline for cross-state generalization!**

---

## DA3 Depth + Vegetation Indices (Jan 5, 2025) - LB 0.56

### Hypothesis
Depth Anything 3 (DA3) provides 3D structure information that could help distinguish vegetation density/height.

### Architecture
- **Backbone:** ConvNeXt-Base
- **Input:** 7 channels (RGB + ExG + VARI + GLI + DA3 Depth)
- **Training:** Full data, 50 epochs, Random KFold CV
- **CV Score:** 0.75 (inflated due to random KFold)

### Issues Found (Inference Mismatch)
Initial submission got **0.36** due to mismatches:
1. IMAGE_SIZE: Training=384, Inference=512 ❌
2. Missing normalization (MEAN/STD) in inference ❌
3. Missing F.softplus in model forward pass ❌

After fixing all mismatches: **LB = 0.56**

### Result
| Metric | Value |
|--------|-------|
| Random KFold CV | 0.75 |
| **Leaderboard** | **0.56** |
| CV-LB Gap | 0.19 |

**Conclusion:** DA3 depth doesn't improve over baseline (0.58). The 7-channel approach is not better than 6-channel RGB+VegIdx.

---

## SAM3 + DA3 Fusion (Jan 5, 2025) - COMPLETED

### Hypothesis
Combine SAM3 encoder features (semantic understanding) with DA3 depth (3D structure) using cross-attention fusion.

### Architecture
- **SAM3:** Extract encoder features (1024-dim) - frozen
- **DA3:** Depth Anything 3 (`da3mono-large`) for depth maps - frozen
- **ConvNeXt-Base:** 7-channel backbone (RGB + VegIdx + Depth)
- **Fusion:** Cross-attention between ConvNeXt and SAM3 features
- **Training:** 5-Fold KFold + Full data final

### Results

| Metric | Value |
|--------|-------|
| 5-Fold CV R² | **0.7017 ± 0.0609** |
| Leaderboard | **TBD** (submitted Jan 6) |

### Training Details
- Used DA3 (Depth Anything 3 `da3mono-large`), NOT DA2
- SAM3 spatial attention with pixel-level masks (grass, clover, dead, plant)
- Feature fusion via multiplication: `features * attention`
- Vegetation-index mask approximation for inference (no SAM3 at inference time)

### Kernel
- Weights: `whymelabs/sam3-da3-spatial-weights`
- Kernel: `whymelabs/biomass-sam3-da3-spatial`
- Public test: 5 rows generated successfully

---

## SAM3 + DA3 Spatial Attention (Jan 6, 2025) - SUBMITTED

### Architecture Update
Improved on the fusion approach with spatial attention:
- **SAM3:** 4-channel spatial masks (grass, clover, dead, plant)
- **DA3:** Depth map (1 channel)
- **Input:** 7-channel (RGB + ExG + VARI + GLI + Depth)
- **Attention:** SAM3 masks used for spatial attention (`features × attention`)
- **Inference:** Vegetation indices used as mask proxy (no SAM3 needed)

### Results

| Metric | Value |
|--------|-------|
| 5-Fold CV R² | **0.7017 ± 0.0609** |
| Leaderboard | **Pending** |

**Note:** CV score slightly lower than DA2-based training (0.7248) but uses correct DA3 as specified.

---

## Summary Table (Updated Jan 6, 2025)

| Model | GroupKFold CV | Random CV | LB Score | Notes |
|-------|---------------|-----------|----------|-------|
| Simple Robust ConvNeXt-Base | ? | ? | **0.58** | **BEST** |
| Ensemble Swin-B + ConvNeXt-L | ? | ? | **0.58** | **BEST** |
| ConvNeXt-L 6ch | ? | ? | 0.57 | Good |
| DA3 Depth 7ch | ? | 0.75 | 0.56 | Depth doesn't help |
| **SAM3 + DA3 Spatial** | ? | **0.70** | **TBD** | DA3 depth + SAM3 attention |
| SAM3 Concept Masks | -0.65 | ? | TBD | Best domain adaptation |
| ConvNeXt-Base 1000px | -1.20 | 0.76 | 0.56 | High CV, low LB |
| Frozen DINOv2 + XGBoost | ? | 0.52 | 0.55 | Small CV-LB gap |

### Key Learnings

1. **Full data training** works better than any CV strategy for this competition
2. **GroupKFold is too pessimistic** - NSW species mismatch causes catastrophic failure
3. **Random KFold is too optimistic** - leaks state information
4. **0.58 ceiling** - likely data/domain limited, not model limited
5. **SAM3 concept masks** - best domain adaptation approach found

---

## SAM3 + Proper Height Modulation (Jan 7, 2025) - SUBMITTED

### Key Insight: Height Correlates DIFFERENTLY with Different Targets!

**Data Analysis:**
| Target | Height Correlation | Implication |
|--------|-------------------|-------------|
| Green | **+0.65** | Height HELPS |
| Dead | -0.05 | Height NEUTRAL |
| Clover | **-0.16** | Height HURTS! |
| GDM | +0.58 | Height HELPS |
| Total | +0.50 | Height HELPS |

### Problem with Previous SAM3+Height+GLCM Approach:
- Used height as unified auxiliary task for ALL targets
- Height gradient helped Green/GDM but HURT Clover prediction
- Resulted in conflicting gradients → worse overall performance
- Mask weights converged to ~0.25 each (useless)

### Proper Height Modulation Design:
1. **Backbone**: ConvNeXt-Base + SAM3 spatial attention (identical to v12)
2. **Height Predictor**: Uses DETACHED features (no gradient interference with backbone!)
3. **Target-Specific Scaling**: Learned per-target height modulation weights
4. **Initialized Based on Correlation Analysis**: Positive for Green/GDM/Total, negative for Clover, zero for Dead

### Learned Height Scales (averaged across folds):
- Green: **~0.55** (positive, as expected)
- Dead: **~0.00** (neutral, as expected)
- Clover: **~-0.37** (NEGATIVE!, as expected)
- GDM: **~0.53** (positive, as expected)
- Total: **~0.33** (positive, as expected)

**The model correctly learned that height HELPS Green/GDM, is NEUTRAL for Dead, and HURTS Clover!**

### Results Comparison:
| Model | Mean CV | Std | Notes |
|-------|---------|-----|-------|
| **SAM3 + Proper Height** | **0.6879** | **0.0426** | ✓ Target-specific scales work! |
| SAM3 + Height + GLCM (wrong) | 0.6553 | 0.0576 | ✗ Mask weights useless (~0.25) |
| SAM3 v12 baseline | ~0.74 | - | 0.61 LB |

### Fold-by-fold Results (Proper Height):
- Fold 1: 0.6443
- Fold 2: 0.6940
- Fold 3: 0.7629
- Fold 4: 0.6887
- Fold 5: 0.6493

### Training Files:
- Training script: `train_sam3_height_proper_modal.py`
- Inference script: `submission_sam3_height_proper.py`
- Weights: `sam3_height_proper_fold{0-4}.pth`

### Submission Results:
- Kernel: https://www.kaggle.com/code/whymelabs/sam3-height-proper-submission

| Version | Constraints | LB Score |
|---------|-------------|----------|
| With constraints | GDM + Total | **0.51** |
| No constraints | None | 0.45 |

**Result: WORSE than SAM3 v12 baseline (0.61 LB)**

### Why Height Proper Failed:

1. **Teacher forcing mismatch**: Training used ground truth height, but inference uses predicted height
2. **Lower CV than baseline**: 0.69 vs 0.74 - height modulation hurt training performance
3. **Larger CV-LB gap**: 0.18 vs 0.13 - worse generalization

### Key Learning:
The height modulation approach added complexity without benefit. The model learned to rely on accurate height during training (teacher forcing), but got noisy predictions at inference time.

---

## Target Constraint Discovery (Jan 7, 2025)

### Ground Truth Relationships

Analyzed training data and discovered **only 3 independent targets**:

| Constraint | Accuracy | Implication |
|------------|----------|-------------|
| **GDM = Green + Clover** | 100% | GDM is derived |
| **Total = Green + Dead + Clover** | 99.7% | Total is derived |

This means:
- **Independent targets**: Green, Dead, Clover (3 values)
- **Derived targets**: GDM, Total (calculated from above)

### Constraint Enforcement Test

Tested on Height Proper model:

| Version | LB Score | Improvement |
|---------|----------|-------------|
| No constraints | 0.45 | baseline |
| With constraints | **0.51** | **+0.06** |

**Constraint enforcement helps!** Now testing on SAM3 v12 baseline.

### SAM3 v12 + Constraints

- Kernel: https://www.kaggle.com/code/whymelabs/sam3-attention-constrained
- Baseline (no constraints): 0.61 LB
- With constraints: **0.62 LB** ✅

**Result: +0.01 improvement! New best score!**

### Code for Constraint Enforcement:
```python
# After ensemble prediction:
avg_pred = np.clip(avg_pred, 0, None)

# Enforce constraints (Indices: Green=0, Dead=1, Clover=2, GDM=3, Total=4)
avg_pred[3] = avg_pred[0] + avg_pred[2]  # GDM = Green + Clover
avg_pred[4] = avg_pred[0] + avg_pred[1] + avg_pred[2]  # Total = Green + Dead + Clover
```

---

## Roadmap to 0.70+ (Jan 8, 2025)

Based on analysis of current pipeline and dataset paper (arXiv:2510.22916).

### Key Bottlenecks Identified:

1. **Metric misalignment**: Averaging in raw space, but metric is weighted log-R²
2. **Geometry/domain shift**: Images have 70×30cm quadrat with perspective variation - not normalized
3. **Prediction parameterization**: Predicting 5 independent values vs Total + fractions

### Priority Improvements:

| # | Change | Effort | Expected Gain | Status |
|---|--------|--------|---------------|--------|
| 1 | Log-space averaging | Low | +0.01-0.02 | **No gain** (0.62) |
| 2 | Quadrat detection + warp | Medium | High | **Not feasible** - no visible frames |
| 3 | Total + softmax fractions head | Medium | High | **Failed** - LB=0.54 (worse!) |
| 4 | Distill SAM3 → lightweight segmenter | Medium | Medium | Skipped |
| 5 | Multi-scale/crop ensemble | Low | Medium | **No gain** (0.62) |

### Log-Space Averaging (Improvement #1)

Changed from:
```python
avg_pred = np.mean(fold_preds, axis=0)
```

To:
```python
log_preds = [np.log1p(np.clip(p, 0, None)) for p in fold_preds]
avg_log = np.median(log_preds, axis=0)  # Median for robustness
avg_pred = np.expm1(avg_log)
```

- Kernel v3: Testing log-space averaging
- Expected: Small but consistent improvement

### Total + Softmax Fractions (Improvement #3)

Instead of 5 independent outputs, predict:
- `t = log1p(Total)` (scalar)
- `p = softmax([p_green, p_dead, p_clover])` (fractions)

Then derive:
- `Total = expm1(t)`
- `Green = Total * p_green`, etc.
- `GDM = Green + Clover`

Benefits:
- Bakes in non-negativity and additivity
- Reduces degrees of freedom
- Directly optimizes most weighted target (Total=0.5)

### Composition Model Results (Jan 8, 2025)

**Training completed on Modal with promising CV:**

| Fold | Val R² |
|------|--------|
| 1 | 0.6561 |
| 2 | 0.7707 |
| 3 | 0.7493 |
| 4 | 0.7402 |
| 5 | 0.6944 |
| **Mean** | **0.7221 ± 0.0413** |

Architecture:
- Same SAM3 spatial attention as v12
- Shared backbone features → split into:
  - Total head: predicts log1p(Total)
  - Composition head: softmax([green, dead, clover])
- derive_targets() reconstructs all 5 values

Loss function:
- 2.0 × MSE(log_total) + 1.0 × KL_div(fractions)
- Weighted heavily toward Total (most important target)

Kernel `sam3-composition` submitted - awaiting LB score.

---

## Pretrained Vegetation Encoder (Jan 10, 2025) - PENDING LB

### Hypothesis
Pretraining ConvNeXt encoder on vegetation segmentation datasets (VegAnn + GrassClover) before fine-tuning on biomass should improve feature quality.

### Pretraining Stage
- **Datasets:** VegAnn (3.7k images) + GrassClover (435 images) = 4.1k total
- **Task:** Vegetation segmentation (foreground/background)
- **Model:** ConvNeXt-Base with features_only=True mode
- **Input:** 3 channels (RGB)
- **Training:** 100 epochs, image size 384
- **Best Val IoU:** 91.23%

### Fine-tuning Stage
- **Input:** 6 channels (RGB + ExG + VARI + GLI vegetation indices)
- **Architecture:** ConvNeXt-Base encoder (pretrained) + regression head
- **Weight loading:** 339/340 layers loaded (first conv expanded 3→6 channels)
- **Training:** 150 epochs max, early stopping patience=20

### Results

| Fold | Val R² |
|------|--------|
| 0 | 0.6006 |
| 1 | 0.5340 |
| 2 | **0.7460** (best) |
| 3 | 0.7190 |
| 4 | 0.5434 |
| **Mean** | **0.6286 ± 0.09** |

### Key Technical Details
- **Normalization:** MEAN = [0.485, 0.456, 0.406, 0.5, 0.5, 0.5], STD = [0.229, 0.224, 0.225, 0.25, 0.25, 0.25]
- **Output:** F.softplus for positive outputs
- **Loss:** HuberLoss(delta=5.0)

### Submission
- Kernel: https://www.kaggle.com/code/whymelabs/biomass-pretrained-vegetation-encoder
- Dataset: whymelabs/pretrained-veg-weights (4 folds, fold 4 corrupted during upload)
- Leaderboard: **PENDING**

### Expected Outcome
CV R² of 0.63 suggests LB around 0.54-0.58 given typical CV-LB gap. Will update with actual LB score.

---

## DINOv2 2-Stream Experiments (Jan 12, 2025)

### Experiment Summary

Following the reference notebook (0.67 LB), we implemented DINOv2 2-stream architecture:
- Split panoramic image into left/right overlapping squares
- Process both through frozen DINOv2-Large backbone
- Pool features: CLS + avg + max per stream
- Concatenate and regress to 3 targets (Clover, Dead, Green)

### Results Table

| Version | Changes | CV R² | LB Score | CV-LB Gap | Notes |
|---------|---------|-------|----------|-----------|-------|
| **V3** | Match reference (448px, MSE, frozen) | **0.7087** | **0.67** | 0.04 | Matches reference! |
| V4 | CPT backbone | 0.6020 | 0.51 | 0.09 | CPT hurts - segmentation ≠ regression |
| **V5** | 518px + Multi-crop + TTA | **0.7138** | **0.67** | 0.04 | Same LB as V3 despite better CV |
| V6 | Log-loss + Unfreeze backbone | -20.30 | - | - | **FAILED** - stopped early |
| V6b | Log-loss only | -0.22 | - | - | **FAILED** - log-loss doesn't work |
| **V7** | **Unfreeze last 4 layers + MSE** | **0.7721** | **0.69** | 0.08 | **+0.02 LB over V5!** Best LB! |
| V8 | Huber loss (frozen backbone) | 0.7058 | - | - | No improvement over MSE |
| **V7b** | GeM pooling + Deeper head | **0.7816** | **0.68** | 0.10 | ❌ OVERFIT! Higher CV but worse LB |
| V7c | Self-attention head + residual | 0.7741 | **TBD** | ? | Pending LB test - attention for generalization? |
| V7d | Unfreeze only 2 layers (vs 4) | 0.7439 | **TBD** | ? | Pending LB test - less overfitting hypothesis |
| V9 | DINOv2-Giant (1.1B params) | 0.7625 | - | - | Giant doesn't help! |
| V10 | Cross-attention between streams | CRASHED | - | - | NaN error - numerical instability |
| V10b | Spatial attention within streams | 0.7073 | - | - | Spatial attention doesn't help |

### Key Findings

1. **CPT hurts performance** - Segmentation pretraining doesn't transfer to regression
2. **Log-space loss fails completely** - Optimization landscape too difficult
3. **518px + TTA provides marginal gains** - CV improved 0.7087 → 0.7138
4. **Reference architecture works best** - Simple MSE + frozen backbone
5. **Unfreezing backbone helps significantly!** - V7 achieved 0.7721 vs V5's 0.7138 (+8%)
6. **Huber loss doesn't help** - V8 (0.7058) slightly worse than V5's MSE (0.7138)

### V7 (Unfreeze + MSE) - COMPLETED Jan 12, 2025 ✅

**Best result so far!**

| Fold | R² |
|------|------|
| 0 | 0.8186 |
| 1 | 0.7631 |
| 2 | 0.7923 |
| 3 | 0.8099 |
| 4 | 0.6767 |
| **Mean** | **0.7721 ± 0.0514** |

Key config:
- Unfreeze last 4 encoder layers
- Differential learning rate: backbone=1e-5, head=1e-3
- Standard MSE loss (NOT log-space)
- Batch size 4 (reduced for gradient computation)

### V8 (Huber Loss) - COMPLETED Jan 12, 2025

| Fold | R² |
|------|------|
| 0 | 0.7459 |
| 1 | 0.6677 |
| 2 | 0.7719 |
| 3 | 0.7267 |
| 4 | 0.6169 |
| **Mean** | **0.7058 ± 0.0562** |

**Conclusion:** Huber loss doesn't provide benefit over standard MSE.

### V7b (GeM + Deeper Head) - COMPLETED Jan 13, 2025 ✅

**Slight improvement in CV but marginal.**

| Fold | R² |
|------|------|
| 0 | 0.8097 |
| 1 | 0.7793 |
| 2 | 0.7971 |
| 3 | 0.8109 |
| 4 | 0.7108 |
| **Mean** | **0.7816 ± 0.0372** |

Key changes from V7:
- Generalized Mean (GeM) pooling instead of avg+max
- Deeper head (3 layers with LayerNorm)
- Larger hidden_dim (768 vs 512)

**Result:** +0.95% CV improvement over V7 (0.7816 vs 0.7721)
- Kernel: https://www.kaggle.com/code/whymelabs/dinov2-2-stream-v7b-submission
- **LB Score: 0.68** ❌ WORSE than V7 (0.69)!

**OVERFITTING DETECTED:**
- CV improved: 0.7721 → 0.7816 (+1.2%)
- LB dropped: 0.69 → 0.68 (-1.4%)
- CV-LB gap increased: 0.08 → 0.10

The deeper head (768 hidden, 3 layers) and GeM pooling added capacity that memorized training patterns but hurt generalization.

### V9 (DINOv2-Giant) - COMPLETED Jan 13, 2025

**Giant backbone did NOT help!**

| Fold | R² |
|------|------|
| 0 | 0.8043 |
| 1 | 0.7366 |
| 2 | 0.7874 |
| 3 | 0.8061 |
| 4 | 0.6779 |
| **Mean** | **0.7625 ± 0.0492** |

Key config:
- DINOv2-Giant (1.1B params vs 304M for Large)
- A100-80GB GPU (required for Giant)
- Batch size 2 with grad accumulation
- Lower backbone_lr (5e-6 vs 1e-5)

**Result:** -1.24% CV compared to V7 (0.7625 vs 0.7721)
**Conclusion:** Larger backbone doesn't help - problem is not model capacity.

### V10 (Cross-Attention) - CRASHED Jan 13, 2025 ❌

**Cross-attention caused numerical instability.**

Error: `ValueError: Input contains NaN`

Issue: The bidirectional cross-attention between left and right streams caused gradient explosion, resulting in NaN predictions during validation.

### V10b (Spatial Attention) - COMPLETED Jan 13, 2025

**Replaced cross-attention with spatial self-attention within each stream.**

| Fold | R² |
|------|------|
| 0 | 0.6527 |
| 1 | 0.7619 |
| 2 | 0.7369 |
| 3 | 0.7639 |
| 4 | 0.6211 |
| **Mean** | **0.7073 ± 0.0591** |

Key changes:
- Self-attention over patch tokens (not cross-attention)
- Pre-LayerNorm architecture (more stable)
- GeM pooling like V7b

**Result:** -7.4% CV compared to V7b (0.7073 vs 0.7816)
**Conclusion:** Spatial attention doesn't help - simpler pooling is sufficient.

### V7c (Self-Attention Head) - COMPLETED Jan 13, 2025

**Self-attention in regression head with residual connections.**

| Fold | R² |
|------|------|
| 0 | 0.8046 |
| 1 | 0.7708 |
| 2 | 0.7953 |
| 3 | 0.8155 |
| 4 | 0.6844 |
| **Mean** | **0.7741 ± 0.0472** |

Key changes from V7b:
- Treats 4 pooled features (left_cls, left_gem, right_cls, right_gem) as a sequence
- Self-attention layer with learnable position embeddings
- Residual connections in the head
- FFN with pre-norm architecture

**Result:** -0.75% CV compared to V7b (0.7741 vs 0.7816)
**Kernel:** https://www.kaggle.com/code/whymelabs/dinov2-2-stream-v7c-submission
**LB Score:** **TBD** - Testing if self-attention helps with generalization (reduces CV-LB gap)

### V7d (Unfreeze 2 Layers) - COMPLETED Jan 13, 2025

**Hypothesis:** V7b overfit (CV +1%, LB -1%), so fewer unfrozen layers should reduce overfitting.

| Fold | R² |
|------|------|
| 0 | 0.7947 |
| 1 | 0.7320 |
| 2 | 0.7530 |
| 3 | 0.8129 |
| 4 | 0.6267 |
| **Mean** | **0.7439 ± 0.0653** |

Key changes from V7:
- Unfreeze only 2 encoder layers (vs 4 in V7)
- Same head architecture as V7 (simpler than V7b/V7c)
- Hypothesis: Less capacity → less overfitting → better LB

**Result:** -3.6% CV compared to V7 (0.7439 vs 0.7721)
**Kernel:** https://www.kaggle.com/code/whymelabs/dinov2-2-stream-v7d-submission
**LB Score:** **TBD** - Testing if less capacity reduces overfitting

### Key Insight (Jan 13, 2025)

After trying multiple architectural improvements:
- GeM pooling + deeper head (V7b): +1% CV but **-1% LB** (OVERFIT!)
- Self-attention head (V7c): -0.75% CV (pending LB)
- Unfreeze 2 layers (V7d): -3.6% CV (testing less overfitting)
- DINOv2-Giant (V9): -1.2% CV
- Spatial attention (V10b): -7% CV vs V7b
- Cross-attention (V10): CRASHED

**V7 (simple unfreeze + MSE) remains the best at LB = 0.69.**

### Overfitting Analysis

| Model | CV R² | LB Score | CV-LB Gap | Overfitting |
|-------|-------|----------|-----------|-------------|
| V3 (frozen) | 0.7087 | 0.67 | 0.04 | Low |
| V7 (unfreeze 4) | 0.7721 | **0.69** | 0.08 | Medium |
| V7b (GeM+deep) | 0.7816 | 0.68 | 0.10 | **High** |
| V7c (attention) | 0.7741 | TBD | ? | Testing |
| V7d (unfreeze 2) | 0.7439 | TBD | ? | Testing |

**Pattern:** More capacity → more overfitting → higher CV but lower LB

V7d tests whether fewer unfrozen layers (2 vs 4) reduces overfitting.
V7c tests whether self-attention in the head helps generalization.

**The 0.79 target seems unreachable with current data/approach.** Every attempt to improve CV leads to overfitting and worse LB.

Best LB so far: 0.69 (V7), need +0.10 to reach target.

Possible next directions:
1. **V7c/V7d results** - Wait for LB to see if less capacity helps
2. **Ensemble** - Combine V5 (frozen) + V7 (unfrozen) for diversity
3. **Different loss function** - Maybe weighted log-R² loss matching eval metric
4. **Accept ceiling** - 0.69 may be close to optimal for this data

---

## DINOv2 2-Stream V13 - View Gating (Jan 14, 2025) - LB 0.68

### Hypothesis
Target-wise learned gating between left/right view predictions could improve ensemble of views.

### Architecture
- **Backbone:** DINOv2-Large (pretrained, unfreeze last 4 layers)
- **Input:** 518×518 × 3ch RGB per view
- **View Gating Module:**
  - Concatenate left+right embeddings (2 × pooled_dim)
  - Learn per-target gate: σ(MLP(concat)) → [0,1]³
  - Output: gate × pred_left + (1-gate) × pred_right
- **Pooling:** CLS + avg + max (3 × embed_dim per stream)
- **Loss:** MSE on raw targets

### Results

| Fold | Val R² |
|------|--------|
| 0 | 0.7790 |
| 1 | 0.7200 |
| 2 | 0.7668 |
| 3 | 0.7739 |
| 4 | 0.6358 |
| **Mean** | **0.7351 ± 0.0539** |

### Submission
- Kernel: https://www.kaggle.com/code/whymelabs/dinov2-2-stream-v13-gating-submission
- Weights: whymelabs/dinov2-v13-gating-weights
- **LB Score: 0.68**

### Analysis

| Model | CV R² | LB Score | CV-LB Gap | Notes |
|-------|-------|----------|-----------|-------|
| V7 (simple unfreeze 4) | 0.7721 | **0.69** | 0.08 | **BEST LB** |
| V13 (view gating) | 0.7351 | 0.68 | 0.055 | Lower CV-LB gap! |
| V7b (GeM + deep head) | 0.7816 | 0.68 | 0.10 | Overfit |

**Key Observations:**
1. V13 has **lower CV** than V7 (0.7351 vs 0.7721) but same LB (0.68 vs 0.69)
2. V13 has **smaller CV-LB gap** (0.055 vs 0.08) - better generalization characteristic
3. View gating adds complexity but doesn't improve LB
4. The view gating module may be learning to average (gates ≈ 0.5) rather than meaningful selection

### Why V13 Underperformed Expectations

1. **Gating might need more training signal:** With only ~360 images, the gating network may not learn meaningful patterns for when to prefer left vs right view

2. **Views are very similar:** Left and right halves of panoramic images are highly correlated - there may not be enough difference for gating to exploit

3. **Added complexity without benefit:** The gating parameters add capacity for memorization without corresponding generalization benefit

### Files
- Training: `kaggle_kernel/train_dinov2_2stream_v13_gating.py`
- Inference: `kaggle_kernel/dinov2_2stream_v13_gating/submission.py`
- Weights: Modal volume `/data/dinov2_v13_gating_fold{0-4}.pth`

---

## DINOv2 CPT + SAM3 Background Removal (Jan 11, 2025) - PENDING LB

### Innovation
Combining two powerful ideas:
1. **Continue PreTraining (CPT):** Train DINOv2-Large on vegetation segmentation (VegAnn dataset) to learn grass/clover distinction
2. **SAM3 Background Removal:** Use SAM3's strength (vegetation vs soil segmentation) to remove background noise

### CPT Stage
- **Dataset:** VegAnn (3,775 images) from HuggingFace
- **Task:** 5-class segmentation (soil, grass, white_clover, red_clover, weeds)
- **Model:** DINOv2-Large + segmentation head
- **Training:** 30 epochs with early stopping
- **Best Val IoU:** 88.54%
- **Weights:** `dinov2_vegetation_cpt.pth`

### Biomass Training Stage
- **SAM3 Mask:** Text prompt "plant vegetation grass" for background removal
- **Masking:** Soft masking (background dimmed to 30%, not zeroed)
- **Architecture:** 2-stream DINOv2 (left/right image halves) + regression head
- **Input:** 448x448, 3 channels (RGB masked)
- **Backbone:** Frozen CPT'd DINOv2-Large
- **Targets:** Green, Dead, Clover (derived: Total = G+D+C, GDM = G+C)

### Results

| Fold | Val R² |
|------|--------|
| 0 | 0.6828 |
| 1 | 0.5331 |
| 2 | **0.7145** (best) |
| 3 | 0.5453 |
| 4 | 0.6058 |
| **Mean** | **0.6163 ± 0.0723** |

### Key Technical Details
- **Pooling:** CLS + avg + max (3 × embed_dim per stream)
- **Regression head:** LayerNorm → Dropout(0.3) → Linear(hidden=512) → GELU → Dropout(0.15) → Linear(3)
- **Output:** F.softplus for positive outputs
- **Optimizer:** AdamW(lr=1e-3, weight_decay=1e-5)

### Files
- CPT script: `cpt_dinov2_vegetation_modal.py`
- Training script: `train_dinov2_cpt_sam3mask_modal.py`
- Inference script: `submission_dinov2_cpt_sam3mask.py`
- Weights: `dinov2_cpt_sam3mask_fold{0-4}.pth` on Modal volume

### Expected Outcome
CV R² of 0.6163 suggests LB around **0.58-0.62** given typical CV-LB gap. This would be competitive with our current best (0.62).

---

## Next Improvements Analysis (Jan 14, 2025)

### Current State
- **Best LB:** 0.69 (DINOv2 2-Stream V7)
- **Target:** 0.70+ (top tier)
- **Gap to close:** +0.01-0.02

### What We Know Works

| Approach | Benefit | Evidence |
|----------|---------|----------|
| DINOv2-Large backbone | Strong features | V7 >> SAM3/ConvNeXt |
| Unfreeze 4 layers | +0.02 LB | V7 (0.69) > V3 (0.67) |
| Simple MSE loss | Stable training | Log-loss failed completely |
| 2-stream (left/right) | Matches reference | 0.67-0.69 LB range |
| Simple head (512 hidden) | Avoids overfitting | V7 > V7b despite lower CV |

### What Doesn't Work

| Approach | Result | Reason |
|----------|--------|--------|
| View gating (V13) | 0.68 LB | Not enough signal for gating |
| GeM + deeper head (V7b) | 0.68 LB | OVERFIT (+1% CV, -1% LB) |
| DINOv2-Giant (V9) | 0.76 CV | Capacity not the issue |
| Cross-attention (V10) | CRASHED | Numerical instability |
| Log-space loss (V6) | -20 R² | Optimization disaster |
| CPT for segmentation (V4) | 0.51 LB | Task mismatch |

### Promising Directions (Ranked by Expected Impact)

#### 1. Ensemble V7 + V5 (frozen) - EXPECTED +0.01-0.02
**Rationale:** V7 (unfrozen, 0.69) and V5 (frozen, 0.67) have different error patterns
- Frozen backbone: more conservative predictions
- Unfrozen backbone: better at hard cases
- Diversity in ensemble typically helps 0.01-0.02

```python
# Simple averaging
pred = 0.5 * pred_v7 + 0.5 * pred_v5

# Or weighted by CV
pred = 0.6 * pred_v7 + 0.4 * pred_v5
```

#### 2. TTA (Test-Time Augmentation) for V7 - EXPECTED +0.005-0.01
**Current state:** V7 doesn't use TTA
**Augmentations:**
- 4 rotations (0°, 90°, 180°, 270°)
- 2 flips (horizontal, vertical)
- Total: 8x TTA

**Note:** V5 already uses TTA (multi-crop), so TTA for V7 would be new.

#### 3. DINOv3 ViT-H+ (840M params) - EXPECTED UNCERTAIN
**Rationale:** Larger, better pretrained backbone
**Concerns:**
- DINOv2-Giant (1.1B) didn't help (V9: 0.76 CV vs V7: 0.77 CV)
- Capacity may not be the bottleneck
- Different architecture (register tokens) might help or hurt

#### 4. Constraint Enforcement Post-processing - EXPECTED +0.005
**Already proven:** SAM3 v12 gained +0.01 from constraints
**Apply to V7:**
```python
pred_gdm = pred_green + pred_clover  # GDM = Green + Clover
pred_total = pred_green + pred_dead + pred_clover  # Total = sum
```

#### 5. Longer Training + Lower LR - EXPECTED NEUTRAL
**Evidence:** V7 uses 12 epochs, V3 used 15 epochs
**Risk:** May overfit more (V7b lesson)

### NOT Recommended

| Approach | Reason |
|----------|--------|
| More unfreezing (6+ layers) | Will overfit like V7b |
| Deeper head | Will overfit like V7b |
| Attention mechanisms | Crashed (V10) or hurt (V10b) |
| Log-space loss | Complete failure |
| CPT on segmentation | Task mismatch |

### Recommended Next Steps

1. **[HIGH PRIORITY] Ensemble V7 + V5** - Quick win, proven technique
2. **[MEDIUM] TTA for V7** - Should help, easy to implement
3. **[MEDIUM] Constraint enforcement** - Already proven on SAM3
4. **[LOWER] DINOv3** - Training now, uncertain outcome
5. **[AVOID] Any head complexity increases** - Leads to overfitting

### The 0.69 → 0.70+ Gap

The gap from 0.69 to 0.70+ is likely:
- NOT about model capacity (Giant didn't help)
- NOT about architecture (attention/gating didn't help)
- POSSIBLY about ensemble diversity
- POSSIBLY about TTA
- POSSIBLY about better augmentations during training
- POSSIBLY about data-limited ceiling

---

## DINOv2 2-Stream V15 - Triple Innovation (Jan 14, 2025) - TRAINING

### Three Architectural Innovations

#### 1. Heteroscedastic Fusion (Confidence-Weighted)
Instead of learning a gate (V13 → 0.5), predict **(mean, uncertainty)** per view and fuse by **inverse-variance weighting**.

```python
# Per stream: head → μ, logσ²
μ_L, logσ²_L = stream_left(features_L)
μ_R, logσ²_R = stream_right(features_R)

# Inverse-variance fusion
w_L = exp(-logσ²_L)
w_R = exp(-logσ²_R)
μ_fused = (w_L * μ_L + w_R * μ_R) / (w_L + w_R + eps)
```

**Why better than V13:** Uncertainty provides implicit supervision - predict wrong → high loss → high σ → low weight.

#### 2. DINO's Own Attention Pooling
Reuse backbone's CLS→patch attention for saliency-weighted pooling (no new parameters).

```python
# Extract attention from last block
attn_weights = backbone.blocks[-1].attn.get_attn()[:, :, 0, 5:]  # CLS→patches
z_attn = (attn_weights @ patch_tokens).mean(dim=1)

# Pooled features: [z_cls, z_avg, z_attn] per stream
```

**Why better than V10b:** V10b added new attention → overfitting. This reuses frozen backbone attention → no new capacity.

#### 3. Patchwise Density Regression (MIL-style)
Predict per-patch contributions and aggregate, enforcing inductive bias that biomass ∝ sum of local densities.

```python
# Per-patch density prediction
density = softplus(patch_mlp(patch_tokens))  # (N, 3) non-negative

# Aggregate with attention weighting
y_stream = (attn_weights @ density).squeeze()

# Token dropout (20-40%) during training for robustness
```

**Why this helps:** Forces model to learn local texture cues (clover leaves, dead patches) rather than global shortcuts.

### Training Config
- Backbone: DINOv2-Large (unfreeze last 4 layers)
- Loss: Gaussian NLL for heteroscedastic + MSE for patch density
- Token dropout: 30% during training
- Regularization: Small σ penalty to prevent uncertainty blow-up

### Expected Outcome
- DINO attention pooling: +0.01-0.02 (very low risk)
- Heteroscedastic fusion: +0.01-0.02 (low risk)
- Patchwise MIL: +0.02-0.03 (medium risk)
- Combined: Target **0.72-0.75** CV, **0.70+** LB

### Results - COMPLETED Jan 14, 2025 ✅

| Fold | R² |
|------|-----|
| 0 | 0.8172 |
| 1 | 0.8017 |
| 2 | 0.8175 |
| 3 | 0.8224 |
| 4 | 0.7197 |
| **Mean** | **0.7957 ± 0.0408** |

**Comparison with V7:**
- V15 (Triple Innovation): **0.7957** CV
- V7 (simple unfreeze): 0.7721 CV
- **Improvement: +0.024 (+3.1%)**

### Files
- Training: `kaggle_kernel/train_dinov2_2stream_v15_innovations.py`
- Weights: Modal volume `/data/dinov2_v15_innovations_fold{0-4}.pth`

### Bag of Tricks (for later)
- **Two-phase training:** 80% MSE → 20% log1p loss with LR/10
- **Ensemble:** V7 + V15 for diversity
- **TTA:** 8x augmentation at inference

---

## DINOv3 V14c - Fair Comparison (Jan 14, 2025) - COMPLETED ✅

### Purpose
Fair comparison between DINOv3 ViT-H+ (840M params) and DINOv2-Large (304M params) using **identical settings as V7**.

### Config (V7 Equivalent)
```python
CONFIG = {
    "epochs": 15,          # Same as V7
    "batch_size": 4,       # Same as V7
    "backbone_lr": 1e-5,   # Same as V7
    "patience": 10,        # Same as V7
    "unfreeze_layers": 4,  # Same as V7
    "hidden_dim": 512,     # Same as V7
    # NO view gating (simple head like V7)
}
```

### Results

| Fold | DINOv3 V14c | DINOv2 V7 |
|------|-------------|-----------|
| 0 | 0.7712 | 0.78 |
| 1 | 0.7351 | 0.77 |
| 2 | 0.7489 | 0.76 |
| 3 | 0.7751 | 0.78 |
| 4 | 0.6340 | 0.74 |
| **Mean** | **0.7329** | **0.7721** |

### Analysis
**DINOv3 underperforms DINOv2 by -0.039 (-5%) even with identical settings!**

#### Root Cause Analysis (Technical)

**1. Patch Size Mismatch (Critical!)**
- DINOv2-L uses **patch size 14** → 518/14 = 37 patches per side = 1369 patches
- DINOv3-H+ uses **patch size 16** → 518 NOT divisible by 16!
- DINOv3 silently crops to 512 → 32×32 = 1024 patches (25% fewer!)
- **Fewer patches = less spatial detail for fine-grained texture/biomass**

**2. Image Size Alignment Issue**
- At img_size=518 (not divisible by 16), DINOv3 crops to nearest multiple
- This shifts content and breaks the two-stream split geometry
- Should use img_size=512 (32×32 patches) or 592 (37×37 to match DINOv2)

**3. CLS Token Behavior Difference**
- DINOv3 paper notes CLS becomes increasingly similar to patch outputs during training
- Our readout (CLS + avg + max) may be extracting less informative representations
- DINOv2's CLS may be more distinct/useful for regression

**4. High Variance from 4 Unfrozen Layers**
- 4 unfrozen layers on 840M model = massive effective capacity
- On ~500 training images, this leads to high variance
- Should reduce to 2 unfrozen layers for 840M model

### V14e - Fixed Experiment (Jan 14, 2025) - COMPLETED ✅

**Critical Bug Found:** AutoImageProcessor was resizing 512→224! Only 14×14=196 patches!

```python
# V14e Fixes:
"img_size": 512,      # Divisible by 16 (was 518)
"unfreeze_layers": 2, # Reduce variance (was 4)
"backbone_lr": 5e-6,  # More conservative (was 1e-5)
# BYPASS AutoImageProcessor - use manual normalization!
```

**V14e Results:**
| Fold | V14c (broken) | V14e (fixed) | V7 (DINOv2) |
|------|---------------|--------------|-------------|
| 0 | 0.7712 | 0.7822 | 0.78 |
| 1 | 0.7351 | 0.7397 | 0.77 |
| 2 | 0.7489 | 0.7730 | 0.76 |
| 3 | 0.7751 | 0.7943 | 0.78 |
| 4 | 0.6340 | 0.6648 | 0.74 |
| **Mean** | **0.7329** | **0.7508** | **0.7721** |

- V14e improved V14c by **+0.018** (AutoImageProcessor fix worked!)
- V14e still trails DINOv2 V7 by **-0.021**

### V14f - Triple Innovation on DINOv3 (Jan 14, 2025) - COMPLETED ✅

Tried applying V15's triple innovation to DINOv3:

**V14f Results:**
| Fold | V14e (simple) | V14f (triple) |
|------|---------------|---------------|
| 0 | **0.7822** | 0.7562 |
| 1 | 0.7397 | **0.7498** |
| 2 | 0.7730 | **0.7802** |
| 3 | **0.7943** | 0.7331 |
| 4 | **0.6648** | 0.6262 |
| **Mean** | **0.7508** | **0.7291** |

**Triple innovation HURTS DINOv3!** V14f (0.7291) is worse than V14e (0.7508).

Why triple innovation works for DINOv2 but not DINOv3:
- DINOv3's register tokens change attention patterns
- Simplified attention pooling (patch norms) isn't as effective as DINOv2's learned attention
- DINOv3's larger capacity needs different regularization

### Final Conclusion (DINOv3 vs DINOv2)
**DINOv2-Large remains superior for biomass prediction:**
- Best DINOv3: V14e (simple head) = CV 0.7508
- Best DINOv2: V15 (triple innovation) = CV 0.7957
- DINOv2 wins by **+0.045** (6% better)
- Register tokens don't help this regression task
- Bigger model ≠ better for small datasets (~357 images)

---

## V15 Bug Fixes & New Variants (Jan 16, 2025)

### Issues Found in V15 Implementation

User code review identified 3 high-impact bugs in original V15:

| Issue | Description | Impact |
|-------|-------------|--------|
| **A: Shared token dropout** | Same mask for both left/right streams | Reduces view diversity |
| **B: Attention/representation mismatch** | Attention computed on pre-last-block, pooling on post-last-block | Inconsistent representation |
| **C: Missing norm1** | `qkv(x)` instead of `qkv(norm1(x))` | Not using model's true attention |

Additional bug in token dropout:
- **Token dropout bias leak**: Masking patches before density head allows biases to output non-zero for dropped tokens
- **Fix**: Mask density OUTPUT instead of patches, then renormalize saliency

### New Variants Tested

| Model | Mean CV R² | Fold Results | Fixes Applied |
|-------|-----------|--------------|---------------|
| **DINOv2 4-stream V2** | **0.7919** | [0.81, 0.78, 0.79, 0.82, 0.75] | V15-style, shared heads, independent dropout, mask density |
| DINOv3 V15b | 0.7529 | [0.79, 0.73, 0.76, 0.76, 0.71] | Complementarity tuning, independent dropout |
| DINOv2 V15c | 0.7253 (crashed) | Fold 0 only | All 3 fixes + pre-block representation → **UNSTABLE** |
| DINOv2 V15d | 0.7192 | [0.73, 0.79, 0.67, 0.78, 0.63] | Stable fixes: norm1, independent dropout, mask density |

### Key Findings

1. **4-stream V2 is best**: 0.7919 CV (matches V15's ~0.80 while being more robust)
2. **Pre-last-block representation causes NaN instability** (V15c crashed)
3. **DINOv3 V15b good for stacking**: Different error profile (0.7529 CV)
4. **Independent token dropout masks are essential** for multi-stream architectures
5. **Masking density output (not patches)** avoids bias leak from dropout

### V15d Stability Fixes Applied

```python
# 1. Independent masks per stream
mask_left = (torch.rand(B, N, 1) > dropout).float()
mask_right = (torch.rand(B, N, 1) > dropout).float()  # Independent!

# 2. Mask density OUTPUT (not patches)
density_left = self.density_head(patches_left) * mask_left

# 3. Renormalize saliency to non-dropped tokens
sal_left = attn_left * mask_left.squeeze(-1)
sal_left = sal_left / (sal_left.sum(dim=1, keepdim=True) + 1e-6)

# 4. Proper norm1 for attention
x_normed = last_block.norm1(x)  # Not just x!
qkv = attn.qkv(x_normed)

# 5. Variance-weighted patch fusion (same as mu)
patch_fused = (w_left * patch_left + w_right * patch_right) / (w_left + w_right)

# 6. Gradient clipping + logvar clamping for stability
logvar = logvar.clamp(-10, 10)
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
```

### Important Insight: "Correct" vs "Better"

**V15d (true attention) performed WORSE than 4-stream V2 (norm-saliency fallback):**
- V15d: 0.7192 CV (true norm1 QKV attention)
- 4-stream V2: 0.7919 CV (norm-based saliency fallback)

**Why "correct" attention hurts:**
1. The "incorrect" norm-saliency acts like a soft texture detector
2. True CLS→patch attention may over-focus on semantically salient but biomass-irrelevant regions
3. The bias leak from "imperfect" dropout may have acted as beneficial regularization

**Recommendation:** For this task, use **norm-based saliency** (token norms), not true backbone attention.

### All Three Variants Are Now Correctly Fixed

| Model | Fixes Applied | CV Score |
|-------|--------------|----------|
| 4-stream V2 | ✅ Mask density, renorm saliency, shared heads | 0.7919 |
| V15b | ✅ Mask density, renorm saliency, variance-weighted fusion | 0.7529 |
| V15d | ✅ True norm1 attention (but worse performance) | 0.7192 |

### OOF Ridge Stacking Results (Jan 16, 2025)

| Model | Clover R² | Dead R² | Green R² | Mean R² |
|-------|-----------|---------|----------|---------|
| **4-stream V2 (OOF)** | 0.7989 | 0.5742 | 0.7960 | 0.7231 |
| **V15b (OOF)** | 0.6292 | 0.4811 | 0.7450 | 0.6184 |
| **Stacked** | **0.8196** | **0.5830** | **0.8186** | **0.7404** |

**Stacking improved CV from 0.7231 → 0.7404 (+0.017 gain)**

Ridge coefficients (by target):
- **Clover**: 4-stream (0.73) + v15b (0.25) - 4-stream dominates
- **Dead**: 4-stream (0.82) + v15b (0.19) - hardest target, 4-stream dominates
- **Green**: 4-stream (0.69) + v15b (0.43) - most complementary

Key insight: V15b provides useful complementary signal despite lower individual performance.

### Technical Notes

**1. Norm-saliency fallback is intentional and beneficial:**
- 4-stream V2 uses `timm` ViTs which don't return attention weights from `block.attn(...)`
- Falls back to norm-based saliency: `patch_norms / patch_norms.sum()`
- This actually OUTPERFORMS true QKV attention (V15d: 0.7192 vs 4-stream: 0.7919)
- Norm-saliency acts as a texture detector which is better for biomass

**2. Pos-embed interpolation not needed:**
- Using `img_size=518` matches DINOv2-Large's native grid (518/14 = 37 patches)
- If changing resolution, would need proper interpolation in `_extract_features_with_attention()`

---

## V16: Left/Right Split (No Aspect Distortion) - Jan 16, 2025

### Critical Discovery: Original Image Dimensions

**Original image size: 2000 x 1000 (WxH)**
- Width: 2000 pixels
- Height: 1000 pixels
- Aspect ratio: **2:1** (panoramic landscape)
- Format: JPEG, 3 channels (RGB)

**Problem with current approach:**
All previous models resize the 2000x1000 image to a square (e.g., 518x518), which:
1. **Distorts aspect ratio** from 2:1 → 1:1
2. **Squashes the image horizontally** (2000→518 = 3.86x downscale vs 1000→518 = 1.93x downscale)
3. May lose spatial information about left/right field distribution

### V16 Solution: Natural Left/Right Split

**Key insight:** The 2000x1000 image naturally splits into two 1000x1000 squares!

```
Original Image (2000x1000):
┌────────────────────────────────────────┐
│         │         │
│  LEFT   │  RIGHT  │
│  HALF   │   HALF  │
│ (0:1000)│(1000:2000)│
│         │         │
└────────────────────────────────────────┘

Split into:
┌──────────┐   ┌──────────┐
│          │   │          │
│   LEFT   │   │  RIGHT   │
│ 1000x1000│   │ 1000x1000│
│  → 518   │   │  → 518   │
│          │   │          │
└──────────┘   └──────────┘
```

**Benefits:**
1. **Preserves aspect ratio**: 1000x1000 → 518x518 (1:1 → 1:1, no distortion!)
2. **Makes 2-stream physically meaningful**:
   - Left stream = left half of pasture field
   - Right stream = right half of pasture field
3. **No information loss** from squashing
4. **Aligns with 2-stream architecture** (was designed for this!)

### V16 Implementation Details

```python
# Dataset: Split panoramic image into left and right halves
def __getitem__(self, idx):
    img = cv2.imread(...)  # 2000x1000

    H, W = img.shape[:2]
    mid = W // 2
    left_half = img[:, :mid, :]   # 0:1000 → 1000x1000
    right_half = img[:, mid:, :]  # 1000:2000 → 1000x1000

    # Horizontal flip augmentation: swap halves AND flip each
    if random.random() < 0.5:
        left_half, right_half = right_half[:, ::-1], left_half[:, ::-1]

    # Resize to 518x518 (preserves 1:1 aspect ratio!)
    left = cv2.resize(left_half, (518, 518))
    right = cv2.resize(right_half, (518, 518))
```

### Model Architecture (V16)

- **Shared DINOv2-L backbone** processes both halves
- **Left stream** extracts features from left half
- **Right stream** extracts features from right half
- **Variance-weighted fusion** combines predictions
- Uses **norm-based saliency** (proven to work well)

### Why This Makes Sense

1. **Pasture fields are spatially heterogeneous** - left and right halves may have different biomass distributions
2. **The fusion layer learns to combine** information from both halves
3. **Horizontal flip augmentation** naturally swaps left↔right, teaching the model to be symmetric
4. **No wasted capacity** on "overlapping windows" that see similar content

### Training Script

Created: `train_dinov2_v16_split.py`

### V16 Results (Jan 16, 2025) ✅ NEW BEST CV!

| Fold | R² |
|------|-----|
| 0 | 0.8211 |
| 1 | 0.7937 |
| 2 | 0.7937 |
| 3 | 0.8388 |
| 4 | 0.7596 |
| **Mean** | **0.8014** |

**This is the NEW BEST CV score!** Improved from:
- 4-stream V2: 0.7919 (+0.0095)
- V15 original: 0.7957 (+0.0057)

**Key insight confirmed:** Preserving aspect ratio by splitting the 2000x1000 image into two 1000x1000 halves (instead of squashing to 518x518) provides a meaningful improvement.

### Comparison: V16 vs Previous Approaches

| Model | CV Score | LB Score | Aspect Distortion | Notes |
|-------|----------|----------|------------------|-------|
| **V15 original** | 0.7957 | **0.71** | Severe (2:1 → 1:1) | **BEST LB** |
| V16 Split | **0.8014** | 0.70 | None (1:1 → 1:1) | Best CV but worse LB |
| 4-stream V2 | 0.7919 | TBD | Severe (2:1 → 1:1) | 4 overlapping windows |
| V15d | 0.7192 | 0.65 | Severe (2:1 → 1:1) | True attention (worse!) |

### LB Results (Jan 16, 2025) ❌ V16 Split didn't beat V15!

**V16 Split: 0.70 LB** (CV was 0.8014, gap: 0.10)
**V15d: 0.65 LB** (CV was 0.7192, gap: 0.07)

**Key finding:** Higher CV doesn't always translate to better LB!
- V16's aspect-ratio preservation helped CV (+0.006 over V15)
- But V15's "squashed" approach generalizes better to hidden test (-0.01 LB)
- Possible explanation: The squashing acts as a form of data augmentation/regularization

**V15 remains the best model at 0.71 LB.**

---

## DINOv2 V17 3-Stream (Jan 16, 2025)

**Hypothesis:** Combine aspect-ratio preservation with multi-stream approach
- V16 Split: left/right halves preserved 1:1 ratio → 0.8014 CV
- 3-stream: left (0-1000), center (500-1500), right (1000-2000) with 50% overlap
- Center crop captures transition zone that left/right miss

### V17 3-Stream Results

| Fold | R² |
|------|-----|
| 0 | 0.8127 |
| 1 | 0.7768 |
| 2 | 0.8000 |
| 3 | 0.8274 |
| 4 | 0.7536 |
| **Mean** | **0.7941** |

**Result:** V17 achieved **0.72 LB** (NEW BEST!) despite slightly lower CV (0.7941) than V16 Split (0.8014).

**Issue identified:** Over-supervision problem!
- Each stream forced to predict full target independently
- Overlapping regions create conflicting gradients
- Center crop supervised for same target as left AND right

### V17b: Fused Supervision Fix - WORSE!

Key changes:
1. **Fused supervision is primary** - only supervise the variance-weighted fused prediction
2. **Per-stream losses downweighted** - lambda=0.1 (10x lower)
3. **Entropy regularization** - prevent model from always trusting one view

**V17b Results:**
| Fold | R² |
|------|-----|
| 0 | 0.8055 |
| 1 | 0.7595 |
| 2 | 0.7907 |
| 3 | 0.8245 |
| 4 | 0.7367 |
| **Mean** | **0.7834** |

**Surprising finding:** V17b (fused supervision) is **WORSE** than V17 by -0.011!

Per-stream supervision may actually help by:
- Forcing each stream to learn discriminative features independently
- Providing more gradient signal during training
- Acting as implicit regularization

### Comparison: 2-stream vs 3-stream

| Model | CV Score | LB Score | Streams | Overlap | Notes |
|-------|----------|----------|---------|---------|-------|
| **V17 (3-stream)** | 0.7941 | **0.72** | 3 | 50% | **NEW BEST!** Per-stream supervision |
| V15 (2-stream) | 0.7957 | 0.71 | 2 | 0% | Squashed to 518x518 |
| V16 Split (2-stream) | **0.8014** | 0.70 | 2 | 0% | 1:1 aspect left/right |
| V17b (3-stream fused) | 0.7834 | - | 3 | 50% | Fused supervision - WORSE CV |

### Next Steps

- [x] OOF ridge stacking: 4-stream V2 + DINOv3 V15b ✅
- [x] Run V16 Split experiment ✅ **0.8014 CV**
- [x] Submit V16 Split to Kaggle ✅ **0.70 LB**
- [x] Submit V15d to Kaggle ✅ **0.65 LB**
- [x] Run V17 3-stream experiment ✅ **0.7941 CV**
- [x] Run V17b (fused supervision) experiment ✅ **0.7834 CV** (worse than V17)
- [x] Submit V17 3-stream to Kaggle ✅ **0.72 LB** (NEW BEST!)
- [ ] Submit 4-stream V2 to Kaggle
- [ ] Submit stacked ensemble to Kaggle

---

## DINOv2 V18 Metric-Aligned + Auxiliary Heads (Jan 17, 2025)

**Hypothesis:** Improve alignment with LB metric and leverage correlated auxiliary data

Key improvements over V17:
1. **Metric-aligned losses:**
   - `L_total_log = MSE(log1p(pred_total), log1p(gt_total))` - weight 0.2
   - `L_gdm_log = MSE(log1p(pred_gdm), log1p(gt_gdm))` - weight 0.1
   - Directly optimizes what LB cares about

2. **Auxiliary heads for regularization:**
   - Height regression (correlation 0.65 with Dry_Green_g) - weight 0.1
   - NDVI regression (correlation 0.35 with Dry_Green_g) - weight 0.05
   - Species classification (15 classes) - weight 0.05
   - State classification (4 classes) - weight 0.02
   - These are NOT used in inference - only for training regularization

3. **Keep norm-saliency from V17** (proven to work)

### V18 Results

| Fold | R² |
|------|-----|
| 0 | 0.8063 |
| 1 | 0.7795 |
| 2 | 0.7986 |
| 3 | 0.8320 |
| 4 | 0.7398 |
| **Mean** | **0.7913** |

**Comparison to V17:** CV improved from 0.7941 → 0.7913 (very similar, within noise)

### Files
- Training: `train_dinov2_v18_metric_aligned.py`
- Weights: `dinov2_v18_fold{0-4}.pth` on Modal volume

---

## DINOv2 V19 Saliency Cross-Attention (Jan 17, 2025)

**Hypothesis:** Cross-attention can refine WHERE TO LOOK, not WHAT TO SEE

Key innovation:
- **Tiny 64-dim projection**, 1 head, no FFN
- Cross-attend between left/center/right patch features
- Only adjusts saliency weights, doesn't change representation space
- α constrained via `α = 0.3 * sigmoid(learnable)`, initialized near 0

### V19 Litmus Test Results (Frozen Backbone)

| Fold | R² | Notes |
|------|-----|-------|
| 0 | **0.7668** | Backbone completely frozen |

**Interpretation:**
- Achieved 0.7668 with FROZEN backbone (0 trainable backbone params)
- Only 524K trainable params (cross-attention + heads)
- α values stayed low (~0.014) - conservative refinement
- This suggests the mechanism is learning useful saliency information

### V19 Full Training Results (Unfrozen Backbone)

| Fold | R² |
|------|-----|
| 0 | 0.8044 |
| 1 | 0.7745 |
| 2 | 0.7982 |
| 3 | 0.8258 |
| 4 | 0.7429 |
| **Mean** | **0.7892** |
| **Std** | 0.0283 |

**Result:** V19 with unfrozen backbone achieved 0.7892 CV - very similar to V17 (0.7941) and V18 (0.7913).

**Conclusion:** Saliency cross-attention doesn't provide significant improvement over norm-saliency baseline.

### Files
- Litmus test: `train_dinov2_v19_saliency_crossattn.py`
- Full training: `train_dinov2_v19_unfrozen.py`
- Weights: `dinov2_v19_fold{0-4}.pth` on Modal volume

---

## Summary: V18 vs V19 vs V17

| Model | CV Score | Key Innovation | Notes |
|-------|----------|----------------|-------|
| **V17 3-Stream** | **0.7941** | Variance-weighted fusion | **Best CV** |
| V18 Metric-Aligned | 0.7913 | Auxiliary heads + log-space losses | Submitted to Kaggle |
| V19 Unfrozen | 0.7892 | Saliency cross-attention | Doesn't improve over V17 |
| V19 Litmus (Frozen) | 0.7668 | Saliency cross-attention | Frozen backbone only |

**Conclusion:** Neither V18 nor V19 improved over V17's 0.7941 CV. The saliency cross-attention mechanism doesn't help.
V18 submitted to validate if metric-aligned losses help LB even without CV improvement.

---

## SigLIP2 NaFlex Experiment (Jan 17, 2025)

### Motivation
SigLIP2 NaFlex is designed for native aspect ratio preservation with variable patch budgets. Since our biomass images are 2:1 panoramas (2048x1024), SigLIP2 NaFlex could potentially preserve more spatial detail than DINOv2's fixed 518x518 resize.

### Key Implementation Details
- **Model:** `google/siglip2-base-patch16-naflex`
- **Patch budget:** `max_num_patches=1024` (handles full 2:1 panoramas)
- **CRITICAL:** Mask-aware pooling (must ignore padded patches)
- **Progressive finetuning:** Phase 1 (Head-only) → Phase 2 (LoRA on last 1 block)
- **Small head:** 256 hidden dim + 0.3 dropout (avoid overfitting)
- **LoRA config:** r=16, alpha=32, target: q_proj, k_proj, v_proj, out_proj

### Configuration
```python
CONFIG = {
    "seed": 42,
    "n_folds": 5,
    "total_epochs": 25,
    "batch_size": 4,
    "head_lr": 1e-3,
    "lora_lr": 5e-5,
    "phase_patience": 4,
    "early_stop_patience": 8,
    "hidden_dim": 256,
    "dropout": 0.3,
    "model_name": "google/siglip2-base-patch16-naflex",
    "max_num_patches": 1024,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_layers": 1,  # Very conservative
}
```

### Results

| Fold | Val R² | Phase Reached |
|------|--------|---------------|
| 0 | 0.6520 | Phase 2 (LoRA) |
| 1 | 0.6358 | Phase 2 (LoRA) |
| 2 | 0.7164 | Phase 2 (LoRA) |
| 3 | 0.6472 | Phase 2 (LoRA) |
| 4 | 0.6634 | Phase 2 (LoRA) |
| **Mean** | **0.6630** | - |
| **Std** | 0.0282 | - |

### Comparison with DINOv2 V17

| Model | CV Score | Difference |
|-------|----------|------------|
| **DINOv2 V17 3-Stream** | **0.7941** | Baseline |
| SigLIP2 NaFlex | 0.6630 | **-0.131** |

### Analysis

**Why SigLIP2 NaFlex underperformed:**

1. **Model capacity:** SigLIP2-Base (86M params) vs DINOv2-Large (304M params) - nearly 4x smaller
2. **Training data:** SigLIP trained on image-text pairs; DINOv2 trained on curated images with self-supervision - DINOv2's visual features may be stronger for this task
3. **Conservative LoRA:** Only last 1 block with LoRA may not be enough adaptation
4. **Different pretraining objective:** SigLIP optimizes contrastive image-text; DINOv2 optimizes self-distillation with local-global consistency - DINOv2's objective aligns better with fine-grained regression

**Potential improvements to try:**
1. **SigLIP2-Large** (400M+ params) - closer model capacity to DINOv2-Large
2. **More aggressive LoRA** - try last 2-4 blocks instead of 1
3. **Auxiliary targets** - add GDM/Height prediction heads like V18
4. **Ensemble** - combine SigLIP2 + DINOv2 for diversity

**Verdict:** SigLIP2 NaFlex native aspect ratio preservation doesn't compensate for smaller model capacity and different pretraining objective. DINOv2-Large remains superior for biomass prediction.

---

## SigLIP2-SO400M NaFlex Experiment (Jan 17, 2025)

### Motivation
Following up on the SigLIP2-Base experiment, we tested the larger SO400M variant (~400M params) to see if increased model capacity closes the gap with DINOv2-Large (304M params).

### Key Implementation Details
- **Model:** `google/siglip2-so400m-patch16-naflex` (400M params)
- **Patch budget:** `max_num_patches=1024`
- **Embed dim:** 1152 (vs 768 for base)
- **CRITICAL:** Mask-aware pooling (same as base)
- **Progressive finetuning:** Phase 1 (Head-only) → Phase 2 (LoRA on last 1 block)
- **LoRA config:** r=16, alpha=32, target: q_proj, k_proj, v_proj, out_proj

### Results

| Fold | Val R² | Phase Reached |
|------|--------|---------------|
| 0 | 0.7195 | Phase 2 (LoRA) |
| 1 | 0.6880 | Phase 2 (LoRA) |
| 2 | **0.7731** | Phase 2 (LoRA) |
| 3 | 0.7048 | Phase 1 |
| 4 | 0.6743 | Phase 2 (LoRA) |
| **Mean** | **0.7119** | - |
| **Std** | 0.0342 | - |

### Comparison

| Model | Params | CV Score | Difference from V17 |
|-------|--------|----------|---------------------|
| **DINOv2 V17 3-Stream** | 304M | **0.7941** | Baseline |
| **SigLIP2-SO400M NaFlex** | 400M | **0.7119** | -0.082 |
| SigLIP2-Base NaFlex | 86M | 0.6630 | -0.131 |

### Analysis

**Improvement from Base to SO400M:**
- +0.049 improvement (0.6630 → 0.7119)
- ~5x larger model gave ~37% of the gap closed

**Why SO400M still underperforms DINOv2:**
1. **Pretraining objective mismatch:** SigLIP is optimized for image-text alignment, not fine-grained visual features
2. **Patch budget efficiency:** Even with 1024 patches, NaFlex may not extract as rich features as DINOv2's dense patch processing
3. **3-stream architecture:** DINOv2 V17 uses 3 overlapping crops with variance-weighted fusion - this architectural advantage persists

**Verdict:** Larger SigLIP2 model helps significantly (+0.049), but DINOv2's self-supervised pretraining objective remains better suited for fine-grained biomass regression. Consider ensembling SigLIP2 + DINOv2 for diversity.

---

## DINOv2 V20 Dynamic Progressive Finetuning (Jan 17, 2025) - ❌ FAILED

### Motivation
Test whether progressive finetuning (Head → LoRA → LayerNorm unfreezing) improves upon the standard frozen backbone + LoRA approach.

### Strategy
1. **Phase 1:** Head-only training (frozen backbone)
2. **Phase 2:** Add LoRA to last 2 transformer blocks (triggered when Phase 1 plateaus)
3. **Phase 3:** Unfreeze LayerNorm only (triggered when Phase 2 plateaus)

### Configuration
```python
CONFIG = {
    "model_name": "vit_large_patch14_dinov2.lvd142m",
    "total_epochs": 25,
    "batch_size": 4,
    "head_lr": 1e-3,
    "lora_lr": 5e-5,
    "layernorm_lr": 1e-5,
    "phase_patience": 4,
    "early_stop_patience": 8,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_layers": 2,  # Last 2 blocks
}
```

### Results

| Fold | Val R² | Final Phase |
|------|--------|-------------|
| 0 | 0.6734 | Phase 3 |
| 1 | 0.5649 | Phase 3 |
| 2 | 0.6642 | Phase 2 |
| 3 | 0.6144 | Phase 2 |
| 4 | 0.5539 | Phase 2 |
| **Mean** | **0.6142** | - |
| **Std** | 0.0486 | - |

### Comparison with Baseline

| Model | CV Score | Difference from V17 |
|-------|----------|---------------------|
| **DINOv2 V17 3-Stream** | **0.7941** | Baseline |
| DINOv2 V20 Dynamic | 0.6142 | **-0.180 (WORSE!)** |

### Analysis

**Why progressive finetuning FAILED:**

1. **LoRA destabilization:** When Phase 2 adds LoRA to the backbone, it disrupts the well-learned head from Phase 1. The transition may have caused catastrophic forgetting.

2. **Wrong finetuning order:** Perhaps LoRA should be applied from the start (jointly optimized with head) rather than added mid-training.

3. **Phase transition too abrupt:** The sudden introduction of trainable backbone parameters may require different learning rate scheduling.

4. **Missing 3-stream architecture:** V20 uses single-stream, while V17 uses 3-stream with variance-weighted fusion - this architectural difference may be more important than the finetuning strategy.

**Verdict:** Progressive finetuning (Head → LoRA → LayerNorm) is **NOT recommended**. The V17 approach of joint head + LoRA training from the start remains superior.

---

## DINOv2-Giant LoRA (Jan 17, 2025) - ❌ FAILED

### Motivation
Test whether scaling up to DINOv2-Giant (1.1B params) improves performance, using conservative LoRA to avoid memory issues.

### Key Implementation Details
- **Model:** `vit_giant_patch14_dinov2.lvd142m` (1.14B params)
- **Strategy:** Head-only → LoRA (K=1 block only) → LayerNorm unfreezing
- **LoRA config:** r=8, alpha=16 (conservative for large model)
- **Batch size:** 2 with gradient accumulation=2 (memory constraints)

### Configuration
```python
CONFIG = {
    "model_name": "vit_giant_patch14_dinov2.lvd142m",
    "total_epochs": 20,
    "batch_size": 2,
    "gradient_accumulation": 2,
    "head_lr": 5e-4,
    "lora_lr": 2e-5,
    "layernorm_lr": 5e-6,
    "phase_patience": 3,
    "early_stop_patience": 6,
    "lora_r": 8,
    "lora_alpha": 16,
    "lora_layers": 1,  # Very conservative - only 1 block
}
```

### Results

| Fold | Val R² | Final Phase |
|------|--------|-------------|
| 0 | 0.6584 | Phase 3 |
| 1 | 0.5943 | Phase 3 |
| 2 | 0.6713 | Phase 3 |
| 3 | 0.5871 | Phase 2 |
| 4 | 0.5619 | Phase 2 |
| **Mean** | **0.6146** | - |
| **Std** | 0.0422 | - |

### Comparison

| Model | Params | CV Score | Difference from V17 |
|-------|--------|----------|---------------------|
| **DINOv2 V17 3-Stream** | 304M | **0.7941** | Baseline |
| DINOv2-Giant LoRA | 1140M | 0.6146 | **-0.180 (WORSE!)** |
| DINOv2-Large | 304M | ~0.79 | Comparable |

### Analysis

**Why Giant FAILED despite 4x more parameters:**

1. **Too conservative LoRA:** With only 1 block and r=8, the Giant model may be severely under-adapted. The larger model needs more adaptation capacity.

2. **Same progressive finetuning issue:** Giant uses the same Head → LoRA → LayerNorm strategy that failed for V20.

3. **Missing 3-stream architecture:** Like V20, Giant uses single-stream while V17 uses 3-stream with variance-weighted fusion.

4. **Smaller batch size:** Effective batch size of 4 (2×2) vs V17's larger batches may hurt convergence.

5. **Overfitting risk:** With 1.14B params and only 357 training images, even LoRA may overfit without proper regularization.

**Verdict:** Simply scaling up model size does NOT help when the finetuning strategy is suboptimal. The 3-stream architecture and joint head+LoRA training from V17 remain more important than raw model capacity.

---

## DINOv3 V16 Dynamic LoRA + 3-Stream (Jan 17, 2025) - ❌ ABANDONED

### Motivation
Test DINOv3 with dynamic LoRA and 3-stream architecture.

### What Happened
Training was stopped before completion because:
1. **Progressive finetuning consistently hurts** - DINOv2 V20 and Giant both got 0.61 CV (vs 0.79 baseline) using the same Head→LoRA→LayerNorm strategy
2. **LoRA module naming issues** - DINOv3's HuggingFace architecture has different module names, causing LoRA application to fail
3. **No point continuing** - Even if LoRA worked, the progressive strategy would likely hurt DINOv3 too

### Verdict
Abandoned in favor of V17-style joint training approach.

---

## DINOv3 V17 Joint Training (Jan 17, 2025) - 🔄 TRAINING

### Motivation
Apply the proven V17 approach (which achieved 0.72 LB) to DINOv3:
- **Joint training** of unfrozen backbone layers + head from the start
- **NO progressive/dynamic finetuning** (it hurts!)
- **3-stream architecture** with variance-weighted fusion

### Key Implementation Details
- **Model:** `facebook/dinov3-vith16plus-pretrain-lvd1689m`
- **Register tokens:** 4 (excluded from pooling)
- **Image size:** 512 (DINOv3's native size)
- **Architecture:** 3-stream with variance-weighted fusion (like V17)
- **Strategy:** Unfreeze last 4 layers + head, train JOINTLY from start
- **NO LoRA** - use simple partial unfreezing (proven to work)

### Configuration
```python
CONFIG = {
    "model_name": "facebook/dinov3-vith16plus-pretrain-lvd1689m",
    "img_size": 512,
    "num_register_tokens": 4,  # CRITICAL: exclude from pooling
    "epochs": 15,
    "batch_size": 4,
    "backbone_lr": 1e-5,  # Same as V17
    "head_lr": 1e-3,      # Same as V17
    "unfreeze_layers": 4, # Same as V17
    "hidden_dim": 512,
    "proj_dim": 256,
    "patch_hidden": 128,
    "dropout": 0.1,
    "token_dropout": 0.3,
}
```

### Previous DINOv3 Results (for reference)
| Variant | CV Score | Notes |
|---------|----------|-------|
| DINOv3 V14e (simple head) | 0.7508 | Best DINOv3 result |
| DINOv3 V14f (triple innovation) | 0.6800 | Triple innovation HURTS! |

### Results

| Fold | Val R² |
|------|--------|
| 0 | 0.6812 |
| 1 | 0.7299 |
| 2 | 0.6578 |
| 3 | 0.7200 |
| 4 | 0.5642 |
| **Mean** | **0.6706** |
| **Std** | 0.0592 |

### Comparison with Previous DINOv3 Results

| Model | CV Score | Difference |
|-------|----------|------------|
| DINOv3 V14e (simple head) | **0.7508** | Baseline |
| DINOv3 V17 Joint (3-stream) | 0.6706 | **-0.080 (WORSE!)** |

### Analysis

**Why 3-stream HURTS DINOv3:**

1. **DINOv3's register tokens:** DINOv3 uses 4 register tokens that may already capture global context, making the 3-stream redundant or conflicting.

2. **Different pretraining:** DINOv3 was trained differently than DINOv2 - its features may not benefit from multi-crop fusion.

3. **Model size:** DINOv3-ViT-H+ (840M) is already larger than DINOv2-L (304M). The added complexity of 3-stream may cause overfitting on our small dataset (357 images).

4. **Simpler is better for DINOv3:** Previous experiments showed triple innovation hurts DINOv3 (V14f: 0.68 vs V14e: 0.75). The 3-stream architecture is another form of complexity that DINOv3 doesn't need.

**Verdict:** For DINOv3, use simple single-stream with frozen backbone. The V14e approach (simple head, minimal modifications) remains the best for DINOv3.

---

## Summary: Progressive Finetuning Experiments

### Key Finding: Progressive Finetuning HURTS Performance

| Experiment | CV Score | Strategy | Result |
|------------|----------|----------|--------|
| **DINOv2 V17 3-Stream** | **0.7941** | Joint head+LoRA | ✅ Best |
| DINOv2 V20 Dynamic | 0.6142 | Head→LoRA→LayerNorm | ❌ -0.18 |
| DINOv2-Giant LoRA | 0.6146 | Head→LoRA→LayerNorm | ❌ -0.18 |

### Lessons Learned

1. **Don't use progressive finetuning:** The Head → LoRA → LayerNorm strategy consistently underperforms joint training.

2. **Joint training is better:** Train head + LoRA together from the start (like V17) rather than adding LoRA mid-training.

3. **Model size doesn't matter if strategy is wrong:** DINOv2-Giant (1.1B) performed identically to V20 (304M) because both used the flawed progressive strategy.

4. **3-stream architecture matters:** V17's 3 overlapping crops with variance-weighted fusion provides consistent gains.

5. **Stick with V17 approach:** Frozen backbone + LoRA + head (all trained jointly) + 3-stream architecture remains the best recipe.

---


## DINOv2 V21 - Fused-Only + Metric-Aligned + Overlap Consistency (Jan 17, 2025)

### Motivation

After V17 achieved 0.72 LB, we identified three issues that may be limiting further improvement:

1. **Over-supervision problem:** V17/V18 supervised each stream (left/center/right) with FULL ground truth. But each stream only sees ~half the vegetation, forcing streams to hallucinate the unseen portion → overfitting.

2. **Loss-metric mismatch:** Training used MSE in linear space, but evaluation uses R² in log1p space with weights (0.1+0.1+0.1+0.2+0.5). Optimizing the wrong objective!

3. **Untapped self-supervision:** The overlapping regions between crops provide FREE supervision (no labels needed).

### Key Changes from V17/V18

| Aspect | V17/V18 | V21 |
|--------|---------|-----|
| Per-stream supervision | ✅ Full GT for each stream | ❌ REMOVED |
| Main loss | MSE on clover/dead/green | Metric-aligned log1p |
| Overlap consistency | ❌ Not used | ✅ Self-supervised |
| Auxiliary heads | V18 only | ✅ Height, NDVI, Species, State |

### Implementation Details

**1. Fused-Only Supervision:**
```python
# V17/V18 (REMOVED in V21):
# nll_left = gaussian_nll_loss(outputs['mu_left'], outputs['logvar_left'], targets)  # BAD
# mse_patch_left = F.mse_loss(outputs['patch_pred_left'], targets)  # BAD

# V21: Only supervise the FUSED prediction
L_metric = metric_aligned_log_mse(outputs['pred'], targets, config)
```

**2. Metric-Aligned Log1p Loss:**
```python
def metric_aligned_log_mse(pred, targets, config, eps=1e-6):
    # Match competition metric: 0.1*Clover + 0.1*Dead + 0.1*Green + 0.2*GDM + 0.5*Total
    pred = F.softplus(pred)  # Ensure positive
    
    pred_clover, pred_dead, pred_green = pred[:, 0], pred[:, 1], pred[:, 2]
    pred_gdm = pred_clover + pred_green
    pred_total = pred_clover + pred_dead + pred_green
    
    # Same for targets...
    
    def log_mse(pred, true):
        return F.mse_loss(torch.log1p(pred + eps), torch.log1p(true + eps))
    
    loss = (0.1 * log_mse(pred_clover, true_clover) +
            0.1 * log_mse(pred_dead, true_dead) +
            0.1 * log_mse(pred_green, true_green) +
            0.2 * log_mse(pred_gdm, true_gdm) +
            0.5 * log_mse(pred_total, true_total))
    return loss
```

**3. Overlap Consistency Loss:**
```
Image layout: 2000x1000 pixels
- Left crop: 0-1000 px
- Center crop: 500-1500 px (50% overlap with both)
- Right crop: 1000-2000 px

Overlap regions:
- Left's right half (cols 500-1000) == Center's left half
- Center's right half (cols 1000-1500) == Right's left half

Self-supervised: density predictions in overlapping regions should MATCH
```

```python
def overlap_consistency_loss(density_left, density_center, density_right, grid_size=37):
    # Reshape to 2D grid: (B, 37, 37, 3)
    density_left_2d = density_left.reshape(B, grid_size, grid_size, T)
    density_center_2d = density_center.reshape(B, grid_size, grid_size, T)
    density_right_2d = density_right.reshape(B, grid_size, grid_size, T)
    
    half = grid_size // 2  # 18
    
    # Overlap 1: Left's right half should match Center's left half
    loss1 = F.mse_loss(density_left_2d[:, :, half:, :], density_center_2d[:, :, :half+1, :])
    
    # Overlap 2: Center's right half should match Right's left half
    loss2 = F.mse_loss(density_center_2d[:, :, half:, :], density_right_2d[:, :, :half+1, :])
    
    return (loss1 + loss2) / 2
```

### Configuration

```python
CONFIG = {
    "epochs": 20,  # More epochs since we removed per-stream supervision
    "batch_size": 4,
    "backbone_lr": 1e-5,
    "head_lr": 1e-3,
    "img_size": 518,
    "model_name": "vit_large_patch14_dinov2.lvd142m",
    # V21: Competition metric weights
    "w_clover": 0.1,
    "w_dead": 0.1,
    "w_green": 0.1,
    "w_gdm": 0.2,
    "w_total": 0.5,
    # V21: Overlap consistency
    "lambda_overlap": 0.5,
    # V21: Auxiliary heads (from V18)
    "lambda_height": 0.1,
    "lambda_ndvi": 0.05,
    "lambda_species": 0.05,
    "lambda_state": 0.02,
}
```

### Hypothesis

**Why this should improve over V17's 0.72 LB:**

1. **Fused-only supervision:** Streams can now specialize on their visible region instead of hallucinating. The fusion layer combines partial information into complete prediction.

2. **Metric-aligned loss:** Training directly on competition metric should close the gap between CV and LB scores.

3. **Overlap consistency:** Free self-supervision that enforces spatial coherence between crops. This regularizes the density predictions without overfitting to labels.

### Files

- Training: `train_dinov2_v21_fused_metric_overlap.py`
- Status: **Ready to train**

### Expected Improvements

| Issue | V17 | V21 Expected |
|-------|-----|--------------|
| CV-LB gap | 0.79 CV → 0.72 LB | Smaller gap due to metric-aligned loss |
| Overfitting | Per-stream supervision | Fused-only reduces overfitting |
| Spatial coherence | None | Overlap consistency enforces it |

---

### V21 Training Results (Jan 17, 2025)

| Fold | Val R² |
|------|--------|
| 0 | 0.7944 |
| 1 | 0.8035 |
| 2 | 0.8124 |
| 3 | **0.8285** |
| 4 | 0.7573 |
| **Mean** | **0.7992** |
| **Std** | 0.025 |

### Comparison with Previous Models

| Model | CV Score | LB Score | CV-LB Gap |
|-------|----------|----------|-----------|
| V17 3-Stream | 0.7941 | 0.72 | 0.074 |
| V18 Metric+Aux | 0.7913 | ? | ? |
| **V21 Fused+Metric+Overlap** | **0.7992** | **TBD** | **TBD** |

### Analysis

**V21 achieved 0.7992 CV** - a small improvement (+0.005) over V17's 0.7941.

**Key observations:**
1. **Overlap consistency converged:** Loss dropped from 0.0141 → 0.0002 (99% reduction)
2. **Metric-aligned training worked:** L_total dropped from 0.44 → 0.005 (98% reduction)
3. **Fused-only didn't hurt CV:** Removing per-stream supervision maintained performance

**Hypothesis for LB improvement:**
- V17 had 0.074 CV-LB gap (0.79 → 0.72)
- V21's metric-aligned loss trains directly on competition metric
- Expected smaller CV-LB gap → potentially higher LB score

### Files
- Training: `train_dinov2_v21_fused_metric_overlap.py`
- Weights: `dinov2_v21_fold{0-4}.pth` on Modal volume
- MD5 hashes saved in manifest

### V21 LB Result: 0.68 ❌

**V21 got 0.68 LB** - worse than V17's 0.72!

**Analysis:**
- CV: 0.7992 → LB: 0.68 = **0.12 CV-LB gap** (worse than V17's 0.074 gap)
- Fused-only supervision didn't help
- Metric-aligned loss didn't close the gap

---

## V21b: V21 with Bug Fixes (Jan 18, 2025)

### Hypothesis

V21 may have issues with RandomRotate90 (breaks overlap assumption) and auxiliary losses:
1. **RandomRotate90 breaks overlap:** Left/Right crops may not spatially overlap after rotation
2. **Overlap loss too strong:** λ_overlap=0.5 may force nonsensical alignment
3. **State auxiliary loss harmful:** State prediction may leak test distribution

### Fixes Applied

```python
# V21b Config changes:
"lambda_overlap": 0.05,  # Was 0.5 - reduced 10x
"lambda_state": 0.0,     # Was 0.02 - disabled completely
"lambda_species": 0.01,  # Was 0.05 - reduced 5x
# RandomRotate90 REMOVED from augmentations
```

### V21b Training Results

| Fold | Val R² |
|------|--------|
| 0 | 0.7657 |
| 1 | 0.7997 |
| 2 | 0.7962 |
| 3 | 0.8036 |
| 4 | 0.7630 |
| **Mean** | **0.7856** |

### V21b LB Result: 0.68 ❌

**Still 0.68 LB** - same as V21. The RandomRotate90/overlap/state fixes weren't the root cause.

---

## V22: MDN Fusion with Gating (Jan 18, 2025)

### Hypothesis

V17-V21 all use variance-weighted fusion: `w = 1/σ²`. This has no **routing** - all streams contribute proportionally to confidence.

**Key insight:** Maybe some crops are just uninformative for certain samples, and we need a gate to learn to **ignore** them entirely.

### Architecture

```
V22: MDN-style fusion with learned gating
- Per-stream predictions: μ_k, σ_k
- Gating network: π = softmax(Gate(concat(pooled_features)))
- Final: Σ π_k * μ_k (ignore variance in fusion, only for gating input)
```

### V22 Result: FAILED ❌

**Gating collapsed:** π always converged to [0.0, 1.0, 0.0] (always picks center)

**Root cause:** No routing signal. Gate just learned to pick the crop with lowest loss variance (center).

---

## V22b: Anti-Collapse Mechanisms (Jan 18, 2025)

### Fixes Applied

1. **Entropy maximization:** `L_entropy = -weight * H(π)` to encourage diversity
2. **Batch balance KL:** `L_balance = KL(mean(π) || uniform)`
3. **Variance-weighted initialization:** Gate initialized to match variance weights

### V22b Result: FAILED ❌

**Gating became uniform:** π ≈ [0.33, 0.33, 0.33] for every sample

**Root cause analysis:**
- Entropy maximization FORCES uniform per-sample
- Batch balance KL with weight 0.5 too strong
- Gate had no real learning signal - uniform minimizes both entropy loss and balance loss

**The gate learned to be uniformly useless instead of selectively useful.**

---

## V22c: VI/EM Responsibilities Gating (Jan 18, 2025)

### Key Insight

The gate needs a **real signal** to learn from. In VI/EM terms:
- **Responsibilities:** r = q(z|x,y) = softmax(log_π + log_likelihood)
- The responsibility tells us which expert **actually fits this sample best** (using the target)
- Train the gate (π) to predict r using KL(π || r.detach())

### Architecture

```python
# Responsibilities (E-step) - computed during training only
log_lik = -0.5 * ((log1p(y) - log1p(μ))² / σ² + log(σ²))  # Per-expert likelihood
r = softmax((log_π + log_lik) / τ)  # Responsibilities

# Routing loss (M-step for gate)
L_route = KL(π || r.detach())  # Train gate to predict responsibilities

# Final prediction uses logit-space residual
log_wvar = log(1/σ²)  # Variance weights in log space
w_final = softmax(log_wvar + β * gate_logits)  # Gate as learned residual
pred = Σ w_final_k * μ_k
```

### Key Differences from V22b

| Aspect | V22b | V22c |
|--------|------|------|
| Gate signal | Entropy maximization | Responsibilities from VI |
| Balance | Per-batch KL to uniform | EMA balance (momentum 0.98) |
| Fusion | π directly | logit-space residual on variance weights |
| Gate weight | Fixed | Ramped 0.1 → 0.5 |
| β (gate strength) | N/A | Ramped 0.0 → 1.0 |

### V22c Training Results

| Fold | Val R² | Route Acc |
|------|--------|-----------|
| 0 | 0.7701 | 93.9% |
| 1 | 0.8049 | 93.7% |
| 2 | 0.7837 | 93.6% |
| 3 | 0.7829 | 94.0% |
| 4 | 0.7711 | 93.7% |
| **Mean** | **0.7825** | **93.8%** |

### Gate Learning Analysis

**Gate learned meaningful routing:**
```
Per-batch π distribution:
  Left:   0.26 ± 0.06
  Center: 0.00 ± 0.01  ← Gate learned to IGNORE center!
  Right:  0.74 ± 0.06
```

**Interpretation:** The gate learned that:
- Right crop is most informative (74% weight)
- Left crop provides secondary information (26% weight)
- Center crop is redundant/uninformative (0% weight)

This makes sense for panoramic pasture images where edges show more variety.

### V22c Submission

- **Kernel:** https://www.kaggle.com/code/whymelabs/dinov2-v22c-vi-responsibilities
- **Status:** Completed on public test
- **LB Score:** TBD (awaiting submission)

### Files

- Training: `train_dinov2_v22c_vi_responsibilities.py`
- Submission: `dinov2_v22c_submission/submission.py`
- Weights: `/tmp/v22c_weights_new/` (uploaded to Kaggle)

---

## Experiment: Safe Blend V17 + V13 + V22c (Jan 18, 2025)

### Motivation

Per expert advice, instead of training new models, blend existing models safely:
- Previous stacking attempt failed (0.06 LB!) due to intercepts + preprocessing mismatches
- Safe blending: non-negative weights, sum=1, NO intercept, blend in log1p space

### Safe Blending Strategy

**Key constraints to avoid catastrophic failures:**

1. **Blend in LOG1P SPACE** - handles scale differences between models
2. **Non-negative weights, sum to 1** - prevents negative coefficients
3. **NO INTERCEPT** - avoids calibration mismatches
4. **Blend BASE COMPONENTS ONLY** - (clover, dead, green)
5. **Derive GDM/Total** - maintains physical consistency

### Blend Weights

Initial weights based on LB performance:
```python
BLEND_WEIGHTS = {
    "v17": 0.45,   # Best single LB (0.72)
    "v13": 0.25,   # Good LB (0.65)
    "v22c": 0.30,  # Strong CV (0.78), LB TBD
}
```

### Implementation

```python
# Convert to log1p space
log_preds = {name: np.log1p(np.clip(preds, 0, None)) for name, preds in preds_dict.items()}

# Weighted average in log1p space
blended_log = sum(w * log_preds[name] for name, w in weights.items())

# Convert back
blended = np.expm1(blended_log)
blended = np.clip(blended, 0, None)

# Derive totals (physical consistency)
total = clover + dead + green
gdm = clover + green
```

### Actual Results

**LB Score: 0.70** (worse than V17's 0.72)

The blend was dragged down by weaker models:
- V17 alone: 0.72 LB (best)
- V13: 0.65 LB
- V22c: ~0.68-0.70 (inferred)
- Blend: 0.70 LB

**Lesson Learned:** Blending only helps when models are similarly strong. Adding weaker models hurts performance even with lower weights.

### Files

- Submission: `blend_v17_v13_v22c/submission.py`
- Kernel: https://www.kaggle.com/code/whymelabs/safe-blend-v17-v13-v22c
- Status: Completed (0.70 LB)

---

## Experiment: V23 Date-Group CV (Jan 18, 2025)

### Motivation

CV-LB gap analysis showed:
- **Random KFold:** CV ~0.78, LB ~0.72 → too optimistic (0.06 gap)
- **State GroupKFold:** CV -1.20 → too pessimistic (NSW species catastrophe)
- **Ideal:** CV that correlates with LB

### Date-Group CV Strategy

**Hypothesis:** Hidden test likely contains same states/species but different sampling events

**Solution:** Use `GroupKFold(groups=Sampling_Date_month_bucket)`

This:
- Removes "same field trip / same lighting" leakage (Random KFold problem)
- Keeps NSW species in all folds (State GroupKFold problem)
- Should produce CV closer to actual LB

### Implementation

```python
from sklearn.model_selection import GroupKFold

# Create month-bucket groups from Sampling_Date
train_df["Sampling_Date"] = pd.to_datetime(train_df["Sampling_Date"])
train_df["date_group"] = train_df["Sampling_Date"].dt.to_period("M").astype(str)

# Use GroupKFold instead of random KFold
groups = train_df["date_group"].values
gkfold = GroupKFold(n_splits=5)

for fold, (train_idx, val_idx) in enumerate(gkfold.split(train_df, groups=groups)):
    # Same date-group never in both train and val
```

### Actual Results - STOPPED EARLY

**Date-Group CV shows very high fold variance (similar to State-GroupKFold):**

| Fold | Train Images | Val Images | Best Val R² |
|------|--------------|------------|-------------|
| 0 | 290 (9 groups) | 67 (1 group) | **0.64** |
| 1 | 287 (8 groups) | 70 (2 groups) | **0.37** ❌ |

Fold 1 fluctuated between -0.29 and 0.37 - catastrophically unstable.

**Conclusion:** Date-Group CV is also too strict. Some date-groups have very different conditions (season, weather) making cross-date generalization difficult. This CV scheme is unsuitable for model selection.

### Files

- Training: `train_dinov2_v23_date_group_cv.py`
- Based on V22c (VI/EM responsibilities gating)
- Status: **Stopped early** (fold variance too high)

---

## DINOv3 ViT-L 3-Stream V3b Enhanced - FROZEN Backbone (Jan 20, 2025)

### Motivation

After DINOv3 V2 (fine-tuned backbone) achieved CV=0.8058 but only LB=0.71 (worse than DINOv2 V17's 0.72 LB despite better CV), we investigated the root cause from the official DINOv3 paper:

**Key findings from DINOv3 paper:**
1. **Frozen backbone recommended:** "We find that a frozen backbone performs best for dense tasks"
2. **Intermediate layer features crucial:** Dense prediction tasks benefit from layers [5, 11, 17, 23], not just final layer
3. **Fine-tuning discouraged:** "Fine-tuning DINOv3 does not lead to better performance"

**Hypothesis:** Fine-tuning DINOv3 (V2) caused overfitting → high CV but poor LB. Using frozen features should generalize better.

### Architecture Changes from V2

| Component | V2 (Fine-tuned) | V3b (Frozen + Enhanced) |
|-----------|-----------------|-------------------------|
| Backbone | Last 2 blocks trainable | **Completely frozen** |
| Features | Final layer only | **4 intermediate layers [5,11,17,23]** |
| Layer weighting | N/A | **Learnable softmax weights** |
| Patch attention | None | **Spatial self-attention** |
| Projection | Linear | **Deep: 1024→1024→512→256** |

### Implementation Details

**1. Learnable Layer Weighting:**
```python
self.layer_weights = nn.Parameter(torch.ones(4) / 4)  # [5, 11, 17, 23]

# During forward:
weights = F.softmax(self.layer_weights, dim=0)
weighted_features = sum(w * hidden_states[i+1] for w, i in zip(weights, layers))
```

**2. Spatial Self-Attention:**
```python
self.spatial_attn = nn.MultiheadAttention(
    embed_dim=256, num_heads=4, dropout=0.1, batch_first=True
)
attended, _ = self.spatial_attn(patch_proj, patch_proj, patch_proj)
patch_proj = self.attn_norm(patch_proj + attended)
```

**3. Deep Projection (instead of linear):**
```python
self.deep_proj = nn.Sequential(
    nn.LayerNorm(1024),
    nn.Linear(1024, 1024), nn.GELU(), nn.Dropout(0.1),
    nn.Linear(1024, 512), nn.GELU(), nn.Dropout(0.1),
    nn.Linear(512, 256),
)
```

### Training Configuration

```python
CONFIG = {
    "img_size": 576,
    "backbone_lr": 0,  # FROZEN
    "head_lr": 1e-3,
    "epochs": 30,
    "batch_size": 4,
    "intermediate_layers": [5, 11, 17, 23],
    "num_attn_heads": 4,
    "attn_dropout": 0.1,
    "token_dropout": 0.3,
}
```

### Training Results

| Fold | Val R² | Learned Layer Weights |
|------|--------|----------------------|
| 0 | 0.7816 | [0.236, 0.255, 0.260, 0.250] |
| 1 | 0.8116 | [0.240, 0.260, 0.262, 0.238] |
| 2 | 0.7889 | [0.237, 0.256, 0.261, 0.245] |
| 3 | 0.7595 | [0.239, 0.255, 0.257, 0.249] |
| 4 | 0.7366 | [0.238, 0.260, 0.260, 0.242] |
| **Mean** | **0.7756** | ~[0.238, 0.257, 0.260, 0.245] |
| **Std** | 0.027 | - |

**Key observation:** Layer weights converge to similar values across folds:
- Layers 11 and 17 (middle of network) get slightly higher weights (~0.26)
- Early layer 5 and late layer 23 get lower weights (~0.24)
- This matches intuition: middle layers capture semantic features most useful for dense prediction

### Comparison

| Model | Backbone | CV Score | LB Score | CV-LB Gap |
|-------|----------|----------|----------|-----------|
| DINOv2 V17 | Last 2 blocks unfrozen | 0.7941 | **0.72** | 0.074 |
| DINOv3 V2 | Last 2 blocks unfrozen | **0.8058** | 0.71 | 0.096 |
| **DINOv3 V3b** | **Frozen + enhanced head** | 0.7756 | **0.68** | 0.096 |

### Actual Results (Jan 21, 2025)

**LB Score: 0.68** ❌ (worse than V2's 0.71)

#### Critical Bug: Transformers Version Mismatch

Initial submission got **0.38 LB** due to transformers version mismatch:
- Training on Modal: used pip `transformers>=4.56.0`
- Initial inference on Kaggle: used default transformers 4.57.1
- DINOv3 model behavior differs significantly between versions!

**Fix:** Added custom transformers wheel (5.0.0.dev0) to match V2's setup:
```python
# Install custom wheel before importing transformers
wheels_to_install = [
    'transformers-5.0.0.dev0-py3-none-any.whl',
    # ... other dependencies
]
```

After fix: **0.68 LB** (still not great, but CV-LB gap now matches expectations)

#### Key Finding: Frozen Backbone Hypothesis FAILED

| Model | CV | LB | Gap |
|-------|-----|-----|-----|
| DINOv3 V2 (fine-tuned) | 0.8058 | 0.71 | 0.096 |
| DINOv3 V3b (frozen) | 0.7756 | 0.68 | 0.096 |

**Conclusions:**
1. **CV-LB gap is consistent** (~0.10) for both approaches
2. **Frozen backbone doesn't generalize better** - it just performs worse overall
3. **Fine-tuning still wins** - V2 (0.71) > V3b (0.68)
4. **DINOv3 paper recommendations don't apply here** - possibly because:
   - Small dataset (357 images) benefits from fine-tuning
   - Regression task differs from dense prediction benchmarks in paper
   - DINOv3's intermediate features may not be as useful for biomass estimation

### Files

- Training: `train_dinov3_vitl_3stream_v3b_enhanced.py` (Modal)
- Submission: `kaggle_kernel/dinov3_vitl_3stream_v3b_submission/submission.py`
- Weights: `whymelabs/dinov3-vitl-3stream-v3b-weights` (Kaggle dataset)
- DINOv3 model: `whymelabs/dinov3-vitl16-model` (Kaggle dataset)
- Kernel: `whymelabs/dinov3-vit-l-3stream-v3b-enhanced`
- Status: **Completed - LB 0.68**

### Lesson Learned

**Always match transformers version between training and inference for DINOv3!**

DINOv3 model outputs differ significantly between transformers versions:
- transformers 4.57.1: predictions [2.10, 24.55, 21.79] → 0.38 LB
- transformers 5.0.0.dev0: predictions [0.73, 35.44, 30.06] → 0.68 LB

This is a critical pitfall when using newer models like DINOv3 that may have evolving implementations in the transformers library.

---

## DINOv3 ViT-L 3-Stream V4 Native - Proper DINOv3 Architecture (Jan 22, 2025)

### Background

After V3b (frozen backbone) also underperformed (0.68 LB vs V17's 0.72), we analyzed WHY DINOv3 is consistently worse than DINOv2 despite better benchmarks. The root cause: **our pipeline has DINOv2-specific assumptions that hurt DINOv3**.

### Analysis: Why DINOv3 Underperforms in Our Pipeline

| Issue | DINOv2 Behavior | DINOv3 Behavior | Impact |
|-------|-----------------|-----------------|--------|
| **Norm-based saliency** | High norms at patch boundaries (artifacts) → useful signal | Register tokens absorb artifacts → uniform norms | Saliency pooling becomes ~uniform, loses advantage |
| **Register tokens** | No registers | 4 registers act as "global memory" | We DISCARD these valuable tokens! |
| **Fine-tuning** | Works well | Model card: "discouraged" | May amplify DINOv2-bias in our head design |

### V4 Native Design: Leverage DINOv3 Properly

Instead of porting DINOv2 assumptions, V4 uses DINOv3-native aggregation:

| Component | V2/V3b (DINOv2-style) | V4 Native (DINOv3-style) |
|-----------|----------------------|-------------------------|
| Backbone | Fine-tune (V2) / Freeze (V3b) | **Frozen** (model card) |
| Register tokens | **Discarded** | **Included** as global memory |
| Patch weighting | Norm-based saliency | **Learned gating** (data-driven) |
| Aggregation | CLS + avg + saliency | **Cross-attention probe** (queries attend over [regs + patches]) |

### Key Architecture Changes

```python
# V3b: DISCARDS register tokens
patch_tokens = hidden[:, 1+num_registers:]  # Throws away registers!

# V4: USES register tokens as global memory
cls_token = hidden[:, 0]
reg_tokens = hidden[:, 1:1+R]  # Global memory!
patch_tokens = hidden[:, 1+R:]

# V3b: Norm-based saliency (DINOv2-specific hack)
patch_norms = patch_proj.norm(dim=-1)
saliency_weights = patch_norms / patch_norms.sum()  # ~uniform for DINOv3!

# V4: Learned patch gating (data-driven)
gate_logits = self.patch_gate(patch_proj)  # Learn importance
gate_weights = F.softmax(gate_logits / temp, dim=1)

# V4: Cross-attention probe (recommended for DINOv3)
kv_tokens = torch.cat([reg_proj, patch_proj], dim=1)  # Registers + patches
queries = self.query_tokens.expand(B, -1, -1)  # Learnable queries
attn_out = self.cross_attn(queries, kv_tokens, kv_tokens)
```

### Final Pooling

V4 combines 4 feature sources (vs V3b's 3):
1. **CLS token** - global classification token
2. **Register mean** - global memory slots (NEW in V4!)
3. **Learned patch attention** - data-driven weighting (replaces norm-saliency)
4. **Cross-attention probe mean** - queries attend over all tokens (NEW in V4!)

### Configuration

```python
CONFIG = {
    "model_name": "facebook/dinov3-vitl16-pretrain-lvd1689m",
    "num_register_tokens": 4,
    "num_query_tokens": 4,    # Cross-attention probe queries
    "num_attn_heads": 4,      # Attention heads
    "gate_temp": 1.0,         # Learned gating temperature
    "proj_dim": 256,
    "hidden_dim": 512,
    # ... other params same as V3b
}
```

### Training Status

**Status:** ✅ SUBMITTED - Awaiting LB score

**CV Results (5-fold):**
| Fold | R² Score |
|------|----------|
| 0 | 0.8209 |
| 1 | 0.7596 |
| 2 | 0.8340 |
| 3 | 0.7939 |
| 4 | 0.7477 |
| **Mean** | **0.7912** |

**CV Comparison:**
- V3b (frozen + old aggregation): 0.7756
- V4 (native DINOv3 design): **0.7912** (+0.016 improvement)

**Submission:**
- Kernel: https://www.kaggle.com/code/whymelabs/dinov3-vit-l-3stream-v4-native
- Dataset: `whymelabs/dinov3-vitl-3stream-v4-weights` (v2 - verified weights)
- LB: TBD (pending)

**Notes:**
- First upload had corrupted weights (MD5 mismatch) - fold 1 failed to load
- Re-downloaded from Modal and re-uploaded as v2 - all folds loaded successfully
- Trainable params: 1,598,343 / 304,727,943 (0.52%)

### Expected Outcome

If V4 succeeds, it validates that:
1. Register tokens contain valuable global context
2. Learned weighting > norm-based saliency for DINOv3
3. Cross-attention probe is the proper way to aggregate DINOv3 features

If V4 fails similarly to V3b, it suggests:
1. DINOv3's advantages (cleaner features, RoPE, Gram anchoring) don't transfer to small-data regression
2. DINOv2's artifacts may actually be USEFUL for our task (norm-saliency as feature)
3. Should focus on DINOv2 V17 + other architectures (ConvNeXt, Swin) for diversity

### Files

- Training: `train_dinov3_vitl_3stream_v4_native.py`
- Submission: `dinov3_vitl_3stream_v4_submission/submission.py`
- Weights dataset: `whymelabs/dinov3-vitl-3stream-v4-weights`

---

## DINOv3 ViT-L 3-Stream V5 - Fine-tuned + Native Architecture (Jan 22, 2025)

### Motivation

V4 Native got 0.68 LB (same as V3b frozen), but V2 fine-tuned got 0.71 LB.

| Version | Backbone | Aggregation | LB |
|---------|----------|-------------|-----|
| V2 | Fine-tuned | DINOv2-style | **0.71** |
| V3/V3b | Frozen | DINOv2-style | 0.68 |
| V4 | Frozen | DINOv3-native | 0.68 |

**Conclusion:** Freezing costs ~0.03 LB regardless of aggregation. Native aggregation alone doesn't recover it.

### V5 Design: Best of Both Worlds

Combine V2's fine-tuning (proven 0.71 LB) with V4's native DINOv3 aggregation:

| Component | V4 Frozen | V5 Fine-tuned |
|-----------|-----------|---------------|
| Backbone | Frozen | **Fine-tuned** (backbone_lr=5e-6) |
| Register tokens | Included | Included |
| Patch weighting | Learned gating | Learned gating |
| Aggregation | Cross-attention probe | Cross-attention probe |

### Configuration

```python
CONFIG = {
    "backbone_lr": 5e-6,  # V5 KEY: Fine-tune backbone
    "head_lr": 1e-3,
    # Native DINOv3 design (from V4)
    "num_register_tokens": 4,
    "num_query_tokens": 4,
    "num_attn_heads": 4,
    "gate_temp": 1.0,
}
```

### Training Status

**Status:** ✅ SUBMITTED - Awaiting LB score

**CV Results (5-fold):**
| Fold | R² Score |
|------|----------|
| 0 | 0.8293 |
| 1 | 0.7891 |
| 2 | 0.8459 |
| 3 | 0.8387 |
| 4 | 0.7763 |
| **Mean** | **0.8159** |

**CV Improvement:**
- V4 (frozen + native): CV 0.7912, LB 0.68
- **V5 (fine-tuned + native): CV 0.8159** (+0.025 improvement!)

**Submission:**
- Kernel: https://www.kaggle.com/code/whymelabs/dinov3-vit-l-3stream-v5-finetuned
- Dataset: `whymelabs/dinov3-vitl-3stream-v5-weights`
- LB: TBD (pending)

### Expected Outcome

- **Best case:** V5 > 0.71 LB (native aggregation helps when combined with fine-tuning)
- **Baseline:** V5 = 0.71 LB (fine-tuning is what matters, aggregation is neutral)
- **Worst case:** V5 < 0.71 LB (native aggregation hurts when fine-tuning)

### Files

- Training: `train_dinov3_vitl_3stream_v5_finetuned.py`
- Submission: `dinov3_vitl_3stream_v5_submission/submission.py`
- Weights dataset: `whymelabs/dinov3-vitl-3stream-v5-weights`

---

## ConvNeXt Panorama Experiments V10-V16 (Jan 24, 2025)

### Motivation

DINOv3 V5 achieved CV 0.82, LB 0.72 - the current best. To find an ensemble partner, we explored ConvNeXt-Large as an alternative architecture that might capture different features (texture/CNN vs semantic/ViT).

**Goal:** Get ConvNeXt to ~0.80 CV to be competitive for ensembling with DINOv3.

### Architecture Evolution

| Version | Architecture | Key Change | CV Score | Notes |
|---------|-------------|------------|----------|-------|
| V10 | 3-pass (L/C/R separate) + Naive concat | Baseline 3-stream | ~0.71 | Naive fusion |
| V11 | 3-pass + GeM pooling + Geometry-aware | GeM pooling | ~0.70 | **FAILED** - GeM destroys features |
| V12 | 3-pass + GAP (fixed GeM) | GAP instead of GeM | ~0.66 | Still volatile |
| V13 | 3-pass + No L/R swap | Disabled augmentation | - | Stopped early |
| V14 | 3-pass + Feature stitching | Layout guard, stitching | ~0.73 | Better but still poor |
| **V15** | **Single panorama (384×1152)** | **Panorama input** | **~0.77** | **Best approach!** |
| V16 | Panorama + Attention + Mass-conserving | Complex head | 0.70 | Over-engineered |

### Key Insights

#### 1. GeM Pooling Bug (V11 → V12)

**Problem:** GeM pooling uses `clamp(x, min=eps)` before power pooling. ConvNeXt features can be **negative**, and GeM destroys this signal by clamping everything to positive values.

```python
# BROKEN - GeM clamps negative ConvNeXt features
def gem_pool(x, p=3.0, eps=1e-6):
    return (x.clamp(min=eps).pow(p).mean(dim=(2,3))).pow(1./p)  # Negative features → eps

# FIXED - Use GAP instead
def gap_pool(x):
    return x.mean(dim=(2,3))  # Preserves negative features
```

**Lesson:** Always check if pooling methods handle your feature distribution correctly.

#### 2. 3-Pass vs Single Panorama (V14 → V15)

**Problem:** Processing Left/Center/Right crops separately loses cross-view spatial reasoning. The model can't see relationships between adjacent crops.

| Approach | How it works | CV Score |
|----------|-------------|----------|
| 3-pass (V10-V14) | Process L/C/R separately, then fuse | 0.70-0.73 |
| **Single panorama (V15)** | Resize full image to 384×1152, single forward pass | **0.77** |

**Why panorama is better:**
1. Preserves global spatial continuity
2. Adjacent crop features can interact in backbone
3. Simpler architecture (no gating/fusion needed)
4. 3:1 aspect ratio matches natural pasture images

#### 3. Over-Engineering Hurts (V16)

V16 added three "improvements" that actually hurt performance:

| Feature | Implementation | Expected Effect | Actual Effect |
|---------|---------------|-----------------|---------------|
| Attention pooling | Learned spatial weights instead of GAP | Better focus | Harder to optimize |
| Mass-conserving head | Total × softmax(proportions) | Explicit Total supervision | Constraint too rigid |
| Multi-scale features | Pool from stages 1/2/3 | Fine + coarse features | Added complexity |

**V16 Results (5-fold):**
| Fold | R² Score |
|------|----------|
| 0 | 0.7073 |
| 1 | 0.7018 |
| 2 | **0.7728** |
| 3 | 0.6432 |
| 4 | 0.6897 |
| **Mean** | **0.7030 ± 0.042** |

**Lesson:** Simple architectures often beat complex ones on small datasets (350 images).

### V15 Details (Best ConvNeXt Approach)

**Architecture:**
```
Input: Full image resized to 384×1152 (3:1 panorama)
       ↓
ConvNeXt-Large backbone (in_chans=3, pretrained)
       ↓
Global Average Pooling → 1536-dim embedding
       ↓
MLP Head → 3 outputs (Clover, Dead, Green)
```

**Key Configuration:**
```python
CONFIG = {
    "height": 384,
    "width": 1152,  # 3:1 aspect ratio
    "backbone_lr": 5e-5,
    "head_lr": 1e-3,
    "model_name": "convnext_large.fb_in22k_ft_in1k",
}
```

**V15 Results (partial, 2 folds before stopped):**
| Fold | R² Score |
|------|----------|
| 0 | 0.7738 |
| 1 | 0.7518 |
| **Mean** | **~0.77** |

### Final Comparison

| Model | Architecture | Mean CV | Best Single Fold |
|-------|-------------|---------|------------------|
| **DINOv3 V5** | ViT-L fine-tuned | **0.82** | 0.85 |
| ConvNeXt V15 | Panorama + GAP | 0.77 | 0.77 |
| ConvNeXt V16 | Panorama + Attn + Mass | 0.70 | 0.77 |
| ConvNeXt V10-V14 | 3-pass variants | 0.70-0.73 | 0.73 |

**Gap Analysis:**
- DINOv3 V5 (0.82) vs ConvNeXt V15 (0.77) = **0.05 gap**
- ConvNeXt still trails DINOv3 significantly
- Ensembling may not provide much benefit given this gap

### Lessons Learned

1. **Panorama > 3-pass:** Single panorama input preserves spatial reasoning better than processing crops separately
2. **GAP > GeM:** GeM pooling destroys negative features; use GAP for ConvNeXt
3. **Simple > Complex:** On small datasets, simpler architectures generalize better
4. **Mass-conserving hurts:** Constraining Total = sum(components) via softmax is too rigid
5. **Backbone LR matters:** ConvNeXt needs higher backbone_lr (5e-5) than DINOv2 (5e-6)

### Next Steps

1. ✅ Run V15 to completion (all 5 folds) to confirm ~0.77 CV
2. Consider ensembling DINOv3 V5 + ConvNeXt V15 despite gap
3. Or focus on improving DINOv3 further since it's clearly the better architecture

### Files

| Version | Training Script | Status |
|---------|-----------------|--------|
| V10 | `train_convnext_3stream_v10.py` | Completed |
| V11 | `train_convnext_3stream_v11_geometric.py` | Completed (failed) |
| V12 | `train_convnext_3stream_v12_gap.py` | Completed |
| V13 | `train_convnext_3stream_v13_no_swap.py` | Stopped early |
| V14 | `train_convnext_3stream_v14_fixed.py` | Completed |
| **V15** | `train_convnext_v15_panorama.py` | **Partial (best)** |
| V16 | `train_convnext_v16_attn_total.py` | Completed |
| **V17-lite** | `train_convnext_v17_lite.py` | ❌ Stopped early (0.59 CV) |
| **V18** | `train_convnext_v18_log.py` | ❌ Buggy (0.71 CV) |
| **V18-sane** | `train_convnext_v18_sane.py` | ✅ Bug fixes (0.758 CV) |
| **V19** | `train_convnext_v19_aug.py` | ❌ EMA bugs, stopped |
| **V20** | `train_convnext_v20_push.py` | ✅ EMA+resize (0.758 CV) |
| **V21** | `train_convnext_v21_attn.py` | ✅ 0.761 CV (residual attention) |
| V22 | `train_convnext_v22_fixes.py` | ❌ 0.758 CV (fixes hurt) |
| **V23** | `train_convnext_v23_gem.py` | ✅ 0.7685 CV (GAP + GeM) |
| **V24** | `train_convnext_v24_blend.py` | ✅ **0.7735 CV** (NEW BEST!) |

---

## ConvNeXt V17-V21 Experiments (Jan 24, 2025)

### V17-lite - Multi-Scale GAP ❌

**Hypothesis:** Multi-scale features (stages 1/2/3) might help.

**Result:** CV ~0.59 - Stopped early, not progressing.

**Conclusion:** Multi-scale doesn't help on this dataset.

---

### V18 - Log-Space Regression ❌ (0.71 CV)

**Hypothesis:** Log-space regression should match the scoring metric (R² in log1p space).

**Critical Bugs Identified:**

1. **Crop construction bug:** Always took top rows (`img[:crop, ...]`), discarding bottom rows where vegetation often is
   ```python
   # BROKEN
   crop = img[:crop, left_start:left_end, :]  # Always takes TOP rows

   # FIXED (V18-sane)
   y0 = max((H - crop) // 2, 0)  # Vertical centering
   crop = img[y0:y1, left_start:left_end, :]
   ```

2. **Gradient killing:** `expm1().clamp_min(0)` kills gradients when predictions are near zero
   ```python
   # BROKEN
   pred = torch.expm1(pred_log).clamp_min(0)  # Gradient = 0 when pred_log < 0

   # FIXED (V18-sane)
   pred_log = F.softplus(raw)  # pred_log >= 0 guaranteed, no clamping needed
   ```

3. **Over-regularization:** Lower backbone_lr (1e-5 vs 5e-5), higher weight_decay - too conservative

**Result:** CV 0.7075 - Below V15's 0.77

---

### V18-sane - Bug Fixes ✅ (0.758 CV)

**All V18 bugs fixed:**

1. ✅ Vertical centering in crop extraction
2. ✅ Softplus for non-negativity (no gradient killing)
3. ✅ V15 optimizer settings (backbone_lr=5e-5, head_lr=1e-3, weight_decay=1e-4)

**Results (1 fold):**
| Fold | R² Score |
|------|----------|
| 0 | 0.7584 |

**Conclusion:** Matches V15's ~0.77 CV when bugs are fixed. Log-space regression is viable.

---

### V19 - V15-Style Aug + EMA ❌ (Failed)

**Goal:** Add V15-style augmentation (HFlip/VFlip, no Rot90) and EMA to V18-sane.

**Critical EMA Bugs:**

1. **EMA initialized while backbone frozen:** Only head params tracked, backbone params not in shadow
   ```python
   # BROKEN - if backbone frozen at EMA creation
   for p in model.parameters():
       if p.requires_grad:  # Backbone params skipped!
           self.shadow.append(p.data.clone())
   ```

2. **Decay too high:** 0.999^30 epochs = 97% initial weights still present
   - For per-epoch updates, need lower decay (0.99 or warmup)

**Result:** Stopped early - not progressing.

---

### V20 - Robust EMA + Progressive Resize ✅ (0.7576 CV)

**Improvements over V18-sane:**

1. **Robust custom EMA:**
   - Track ALL floating-point params (not gated by `requires_grad`)
   - Decay warmup: 0.90 → 0.995 over 200 updates
   - Per-batch updates (not per-epoch)

2. **Progressive resize:** 384px → 448px (last 5 epochs)

3. **V15-style aug:** HFlip + VFlip (no Rot90 - orientation matters)

**EMA Implementation:**
```python
class EMA:
    def __init__(self, model, decay=0.995, decay_start=0.90, warmup_updates=200):
        # Track ALL params regardless of requires_grad
        self.shadow = {}
        for name, p in model.named_parameters():
            if p.data.is_floating_point():
                self.shadow[name] = p.data.detach().clone()

    def update(self, model):
        self.num_updates += 1
        # Linear ramp from decay_start to decay
        if self.num_updates < self.warmup_updates:
            t = self.num_updates / self.warmup_updates
            d = self.decay_start + t * (self.decay - self.decay_start)
        else:
            d = self.decay

        for name, p in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d).add_(p.data, alpha=(1.0 - d))
```

**Results (1 fold):**
| Fold | R² Score |
|------|----------|
| 0 | 0.7576 |

**Conclusion:** Matches V18-sane. Progressive resize and EMA don't provide significant gains.

---

### V21 - Residual Spatial Attention Pooling ✅ (0.761 CV)

**Hypothesis:** Learnable attention pooling might help focus on vegetation regions.

**Architecture:**
```
backbone (global_pool="") → (B, C, H, W) spatial features
    ↓
GAP: feat.mean((2,3)) → (B, C)
AttnPool: sigmoid(conv1x1(feat)) weighted pooling → (B, C)
    ↓
emb = GAP + α * AttnPool  (α initialized to 0)
    ↓
MLP head → softplus → predictions
```

**Key Design:**
- α=0 initialization: Model starts as pure GAP (V20-equivalent)
- Only learns to use attention if it helps
- Cannot collapse like V16's softmax attention

**Training Progress:**
| Epoch | Val R² | α |
|-------|--------|---|
| 1 | -0.004 | 0.0005 |
| 5 | 0.639 (EMA) | 0.0012 |
| 25 | 0.738 (EMA) | 0.021 |
| 30 | 0.745 (EMA) | 0.019 |
| 31 | 0.758 (EMA) | 0.020 | ← Progressive resize starts (448px)
| **35** | **0.761 (EMA)** | **0.020** | ← Final

**Results (1 fold):**
| Fold | R² Score |
|------|----------|
| 0 | **0.7610** |

**Analysis:**
- α converged to ~0.02 (small but non-zero contribution from attention)
- Progressive resize (384→448) in last 5 epochs helped: 0.745 → 0.761
- **Best ConvNeXt CV so far** (0.761 vs V15's 0.77)

**Files:** `train_convnext_v21_attn.py`
**Weights:** `convnext_large_v21_fold0.pth` (MD5: 75cde15d9ffbc216193a1b1d62706a01)

---

### V22 - "Gradient Starvation Fix" ❌ (0.758 CV - WORSE than V21!)

**Hypothesis:** V21's α=0 init caused gradient starvation to the attention branch.

**"Fixes" Applied:**
1. α = sigmoid(raw), raw=-2.0 → α≈0.12 (not 0)
2. Centered residual: `emb = gap + α * (attn - gap)`
3. Panorama crop jitter (±8% vertical, horizontal slide)
4. Extended progressive resize: 25@384 + 10@448
5. Mild stochastic depth: drop_path_rate=0.05

**Results (1 fold):**
| Fold | R² Score |
|------|----------|
| 0 | 0.7578 |

**Comparison:**
| Version | CV Score | α trajectory |
|---------|----------|--------------|
| **V21** | **0.7610** | 0 → 0.02 (learned) |
| V22 | 0.7578 | 0.12 → 0.13 (forced) |

**Why V22 is WORSE:**

1. **α=0.02 was optimal, not a bug:** V21 learned that minimal attention (α≈0.02) is best for this task. Forcing α=0.12 adds noise.

2. **"Gradient starvation" was actually "gradient discovery":** V21's attention branch learned slowly because it *should* contribute minimally. The model correctly discovered GAP is almost sufficient.

3. **Centered residual hurts:** `(attn - gap)` forces attention to learn the *difference* from GAP, but maybe the model needs raw `attn` signal.

4. **Crop jitter may add noise on small data:** 357 images may not benefit from augmentation diversity - it just adds variance.

**Key Lesson:** Don't "fix" things that aren't broken. V21's slow α growth was the model finding the right solution, not a training pathology.

**Files:** `train_convnext_v22_fixes.py`

---

### V23 - GAP + GeM Concat Pooling ✅ (0.7685 CV - NEW BEST!)

**Key Insight:** V21's α≈0.02 was NOT a bug - it was the model correctly learning that 1×1 conv attention provides minimal useful signal. The attention mechanism was too weak (just channel-wise linear scoring), not trainable enough.

**Solution:** Replace weak attention with GeM (Generalized Mean) pooling - a proven technique that naturally focuses on high-response regions.

**Architecture:**
```
backbone (global_pool="") → (B, C, H, W) spatial features
    ↓
┌─────────────────┬─────────────────────┐
│ GAP             │ GeM(ReLU(feat))     │
│ feat.mean(2,3)  │ "soft max pooling"  │
│ → (B, C)        │ → (B, C)            │
└────────┬────────┴──────────┬──────────┘
         └──── concat ───────┘
                 ↓
            emb (B, 2C)  # 3072-dim for ConvNeXt-L
                 ↓
           MLP head → softplus → predictions
```

**GeM Implementation:**
```python
class GeM(nn.Module):
    """Generalized Mean pooling: (mean(x^p))^(1/p)
    p=1: average pooling
    p→∞: max pooling
    p=3: "soft max" focusing on high-response regions
    """
    def __init__(self, p=3.0, eps=1e-6, trainable=True):
        super().__init__()
        self.eps = eps
        if trainable:
            self.p = nn.Parameter(torch.tensor(p))
        else:
            self.register_buffer('p', torch.tensor(p))

    def forward(self, x):
        x = x.clamp(min=self.eps)  # Avoid negative values
        return x.pow(self.p).mean(dim=(2, 3)).pow(1.0 / self.p)

# In forward pass:
feat = self.backbone(panorama)  # (B, C, H, W)
gap = feat.mean(dim=(2, 3))     # (B, C) - preserves negative features
gem = self.gem(F.relu(feat))    # (B, C) - ReLU required (GeM needs non-negative)
emb = torch.cat([gap, gem], dim=1)  # (B, 2C)
```

**Why GeM Works Better Than Attention:**
1. **No learnable weights to fail:** GeM is parameterized by single `p` value
2. **Focuses on high-response regions:** Naturally emphasizes areas with strong activations (vegetation)
3. **Complementary to GAP:** GAP captures average, GeM captures peaks - together they're more informative
4. **ReLU before GeM:** ConvNeXt features can be negative; ReLU isolates positive activations

**Training Progress:**
| Epoch | Val R² | GeM p |
|-------|--------|-------|
| 1 | 0.025 | 2.99 |
| 10 | 0.707 (EMA) | 3.05 |
| 25 | 0.752 (EMA) | 3.04 |
| 30 | 0.757 (EMA) | 3.06 |
| 31 | 0.766 (EMA) | 3.06 | ← Progressive resize starts (448px)
| **35** | **0.7685 (EMA)** | **3.08** | ← Final

**Results (1 fold):**
| Fold | R² Score |
|------|----------|
| 0 | **0.7685** |

**Comparison with V21/V22:**
| Version | Pooling | CV Score | Learned params |
|---------|---------|----------|----------------|
| V21 | GAP + α*Attn | 0.7610 | α→0.02 (attn ignored) |
| V22 | GAP + 0.12*Attn | 0.7578 | α forced (worse) |
| **V23** | **GAP ∥ GeM** | **0.7685** | **p→3.08 (near init)** |

**Why V23 Succeeds Where V21/V22 Failed:**
- V21's attention was too weak (1×1 conv = channel-wise linear scoring)
- V22 tried to force attention to contribute - made things worse
- V23 uses GeM which provides **genuinely different information** from GAP
- GeM p stays near 3.0 - no instability, just soft max pooling

**Files:** `train_convnext_v23_gem.py`
**Weights:** Modal volume `/data/convnext_large_v23_fold0.pth`

---

### V24 - Improved Panorama Construction ⚠️ (0.7735 CV, 0.56 LB - HUGE GAP!)

**Building on V23's GAP + GeM, adding panorama construction improvements:**

1. **Seam Blending:** Linear ramp (24px) at crop boundaries
   - Reduces hard seam artifacts that CNNs can overfit
   - Smooth transitions between left/center/right crops

2. **Zoom Jitter:** Scale ∈ [0.85, 1.0] during training
   - Helps CNN learn scale robustness (where ViTs excel)
   - `crop = base_crop * uniform(0.85, 1.0)`

3. **Extended Progressive Resize:** 20@384 + 15@448 (was 25@384 + 10@448)
   - More high-resolution training epochs
   - Keeps learning alive longer at high resolution

4. **Conservative LR Drop:** backbone ÷3, head ÷2 (was ÷4, ÷3)
   - Prevents learning from dying at resolution switch

**Training Progress:**
| Phase | Epoch Range | Best Val R² |
|-------|-------------|-------------|
| 384px | 1-20 | 0.7078 |
| 448px | 21-35 | **0.7735** |

**Results (1 fold):**
| Fold | R² Score |
|------|----------|
| 0 | **0.7735** |

**Comparison with V23:**
| Version | CV Score | Improvement |
|---------|----------|-------------|
| V23 | 0.7685 | - |
| **V24** | **0.7735** | **+0.005 (+0.65%)** |

**Files:** `train_convnext_v24_blend.py`
**Weights:** Modal volume `/data/convnext_large_v24_fold0.pth` (MD5: 6c28c5238f8fdd81df19e683545e7078)

**⚠️ LB Result: 0.56 (Jan 25, 2025) - DISAPPOINTING!**

Despite the best CV score (0.7735), **LB is only 0.56** - same as earlier ConvNeXt models!

| Model | CV | LB | Gap |
|-------|-----|-----|-----|
| DINOv3 V5 | 0.82 | 0.72 | 0.10 |
| **ConvNeXt V24** | **0.7735** | **0.56** | **0.21** |

**Key Insight: ConvNeXt has 2× the CV-LB gap of DINOv3!**

This confirms that:
1. **Self-supervised features (DINOv3) generalize much better** than supervised ImageNet features (ConvNeXt)
2. **ConvNeXt improvements only helped CV, not LB** - all the seam blending, zoom jitter, etc. just improved memorization
3. **Ensemble value is questionable** - if ConvNeXt overfits to same patterns as the training set, it won't add diversity
4. **For this competition, DINOv3 >> ConvNeXt** regardless of CV score

---

### Key Lessons from V17-V24

1. **Bug detection matters more than architecture:**
   - V18 failed due to crop/gradient bugs, not the log-space approach
   - V18-sane matched V15 after bug fixes

2. **EMA implementation is tricky:**
   - Must track ALL params, not just requires_grad=True
   - Need decay warmup for responsiveness early in training
   - Per-batch updates, not per-epoch

3. **Residual attention pooling works with α=0 init (V21):**
   - α=0 init is NOT gradient starvation - it's "gradient discovery"
   - Model learned α≈0.02 was optimal (minimal attention)
   - V21: 0.761 CV

4. **Don't "fix" working behavior (V22):**
   - Forcing α=0.12 (V22) was WORSE than letting model learn α=0.02 (V21)
   - Sometimes slow learning is the model finding the right answer
   - V22: 0.758 CV (worse than V21!)

5. **When attention fails, try GeM pooling (V23):**
   - V21's α→0.02 meant attention was too weak, not gradient-starved
   - 1×1 conv attention = channel-wise linear scoring (too simple)
   - GeM provides genuinely different information from GAP
   - V23: 0.7685 CV

6. **Progressive resize + conservative LR drop (V24):**
   - V24 jumped from 0.7078 to 0.7735 in 448px phase
   - Extended high-res (15 epochs) + conservative LR drop (÷3, ÷2)
   - V24: **0.7735 CV (NEW BEST ConvNeXt!)**

7. **Data augmentation for CNNs (V24):**
   - Seam blending reduces overfitting to crop boundaries
   - Zoom jitter helps CNNs learn scale robustness
   - Both contributed to V24's improvement over V23

8. **Don't over-engineer on small data (V25):**
   - V25 added: GMP pooling, State embedding, LLRD, TTA
   - Result: **0.7695 CV (worse than V24's 0.7735!)**
   - GMP may be redundant with GeM
   - State embedding overfits on 357 images
   - TTA gave only +0.0001 improvement
   - Lesson: More features ≠ better on small datasets

9. **CV improvements don't transfer to LB for ConvNeXt (V24):**
   - V24 achieved 0.7735 CV (best ConvNeXt ever)
   - **LB was only 0.56** - same as much simpler ConvNeXt models!
   - CV-LB gap: 0.21 (2× worse than DINOv3's 0.10 gap)
   - **Self-supervised features (DINOv3) generalize far better than supervised (ConvNeXt)**
   - Lesson: High CV with ConvNeXt = overfitting, not progress

### Summary Table

| Version | Key Innovation | CV Score | Status |
|---------|---------------|----------|--------|
| V15 | Panorama + GAP | 0.77 | ✅ Reference |
| V16 | Attn + Mass-conserving | 0.70 | ❌ Over-engineered |
| V17-lite | Multi-scale GAP | 0.59 | ❌ Stopped early |
| V18 | Log-space (buggy) | 0.71 | ❌ Bugs hurt |
| V18-sane | Log-space (fixed) | 0.758 | ✅ Matches V15 |
| V19 | V18-sane + EMA | - | ❌ EMA bugs |
| V20 | Robust EMA + resize | 0.758 | ✅ Works |
| V21 | Residual attention (α=0 init) | 0.761 | ✅ Good |
| V22 | α=0.12 init + crop jitter | 0.758 | ❌ Fixes backfired |
| V23 | GAP + GeM concat pooling | 0.7685 | ✅ Good |
| **V24** | **+ Seam blend + Zoom jitter + Extended resize** | **0.7735** | ⚠️ **LB=0.56!** |
| V25 | + GMP + State embed + LLRD + TTA | 0.7695 | ❌ Worse than V24 |

---

## DINOv2 Log-Space Loss Experiment (Jan 26, 2026)

### Hypothesis
The competition evaluates using R² on log(1+y) transformed targets, but we train with raw MSE loss. This metric mismatch could explain the CV-LB gap. Training with log-space loss should align training with evaluation.

### Implementation
- Created `train_dinov3_v5_logspace_modal.py`
- Key changes:
  ```python
  def log_space_mse_loss(pred, target):
      pred_clipped = F.softplus(pred)
      pred_log = torch.log1p(pred_clipped)
      target_log = torch.log1p(target)
      return F.mse_loss(pred_log, target_log)
  
  def gaussian_nll_loss_logspace(mu, logvar, target):
      mu_clipped = F.softplus(mu)
      mu_log = torch.log1p(mu_clipped)
      target_log = torch.log1p(target)
      var = torch.exp(logvar) + 1e-6
      loss = 0.5 * (logvar + (target_log - mu_log) ** 2 / var)
      return loss.mean()
  ```

### Results - FAILED ❌

| Fold | Log-Space CV | Baseline CV (V5) |
|------|-------------|------------------|
| 1 | 0.6043 | ~0.68 |
| 2 | 0.5887 | ~0.73 |
| 3 | 0.6815 | ~0.66 |
| 4 | 0.5887 | ~0.72 |
| **Mean** | **~0.62** | **0.82** |

**Result: CV dropped from 0.82 to ~0.62 (-0.20)** 

### Issues Observed
1. **Training loss exploded** (2 → 1392 → 3772) while validation R² kept improving
2. The Gaussian NLL's `logvar` term caused numerical instability
3. Despite exploding loss, model predictions remained reasonable (R² ~0.60)

### Key Insight
**The metric mismatch hypothesis was WRONG.**

The original raw MSE training works better because:
1. DINOv2 features already capture the right information
2. Log-space loss may distort gradients for small values
3. The model naturally learns to predict in the right scale
4. The CV-LB gap is NOT due to metric mismatch

### What We've Tried (All Failed to Improve Beyond 0.72 LB)

| Approach | Result | Notes |
|----------|--------|-------|
| Ensemble | LB 0.72 | No improvement |
| TTA | LB 0.72 | No improvement |
| Joint GrassClover | LB 0.68 | Made it worse |
| Log-space loss | CV 0.62 | Much worse CV |
| ConvNeXt (all versions) | LB 0.56 | 2× CV-LB gap |
| SigLIP backbone | CV 0.38 | Far below baseline |
| EVA-02 backbone | Failed | API issues |

### Current Best
- **DINOv3 V5**: CV=0.82, LB=0.72
- **Gap to top**: 0.08 (top is 0.80)
- **Competition ends**: Jan 28, 2026 (2 days)

---

## 🏁 COMPETITION CONCLUDED (Jan 28, 2026)

### Final Results

| Metric | Score | Notes |
|--------|-------|-------|
| **Our Public LB** | 0.72 | DINOv2 V17 3-Stream, DINOv3 V5 |
| **Our Private LB** | 0.60 | -0.12 drop from public |
| **Winner's Score** | 0.69 | Private LB |
| **Our Final Rank** | 588 | |

### Key Insights from Final Results

1. **Massive Public-to-Private Drop (-0.12)**
   - Public LB was evaluated on 50% of hidden test
   - Our models overfit to the public test distribution
   - This confirms the CV-LB gap issue was real but underestimated

2. **CV-LB Gap Analysis (Updated)**

   | Model | CV | Public LB | Private LB | Total Gap |
   |-------|-----|-----------|------------|-----------|
   | DINOv3 V5 | 0.82 | 0.72 | 0.60 | **0.22** |
   | DINOv2 V17 | 0.79 | 0.72 | 0.60 | **0.19** |

   The true generalization gap was **0.19-0.22**, not the 0.07-0.10 we estimated.

3. **What the Winner Did Differently**
   - Winner achieved 0.69 private (vs our 0.60)
   - 0.09 gap suggests fundamentally different approach
   - Likely better handling of state/species distribution shift

### Lessons Learned

1. **Random KFold CV is Dangerous**
   - Our 0.82 CV was wildly optimistic
   - True performance was 0.60 (0.22 gap!)
   - GroupKFold by state was closer to reality but too pessimistic

2. **DINOv2/v3 Features Generalize Well (Relatively)**
   - Still had significant public→private drop
   - But likely better than ConvNeXt (which had 0.21 CV-LB gap on public alone)

3. **Blending/Ensembling Didn't Help**
   - Both arithmetic mean and geometric mean gave same 0.60 private
   - Need diverse architectures with different failure modes

4. **What We Should Have Done**
   - More aggressive regularization (dropout, weight decay)
   - Pseudo-labeling on test set
   - Domain adaptation techniques
   - Simpler models with less capacity

### Project Archived

All training scripts, weights, and experiments are archived in `_archive/`:
- `_archive/experiments/` - All experiment directories
- `_archive/training_scripts/` - Modal training scripts
- `_archive/weights/` - Saved model weights
- `_archive/submissions/` - Kaggle submission scripts

---
