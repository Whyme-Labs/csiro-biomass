"""
Download VegAnn Dataset from HuggingFace
========================================
3775 vegetation/background segmentation images for pretraining.
"""
from datasets import load_dataset
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import os

# Download to local directory
OUTPUT_DIR = Path("/tmp/vegann")
OUTPUT_DIR.mkdir(exist_ok=True)

print("Loading VegAnn dataset from HuggingFace...")
dataset = load_dataset("simonMadec/VegAnn")

print(f"Dataset structure: {dataset}")
print(f"Train samples: {len(dataset['train'])}")

# Check what's in a sample
sample = dataset['train'][0]
print(f"\nSample keys: {sample.keys()}")

# Save images and masks
train_dir = OUTPUT_DIR / "train"
train_dir.mkdir(exist_ok=True)
(train_dir / "images").mkdir(exist_ok=True)
(train_dir / "masks").mkdir(exist_ok=True)

print(f"\nSaving {len(dataset['train'])} images...")

for i, sample in enumerate(tqdm(dataset['train'])):
    # Save image
    img = sample['image']
    if isinstance(img, Image.Image):
        img.save(train_dir / "images" / f"{i:05d}.png")

    # Save mask (key is 'mask' not 'annotation')
    mask = sample['mask']
    if isinstance(mask, Image.Image):
        mask.save(train_dir / "masks" / f"{i:05d}.png")

print(f"\nSaved to {OUTPUT_DIR}")
print(f"Images: {len(list((train_dir / 'images').glob('*.png')))}")
print(f"Masks: {len(list((train_dir / 'masks').glob('*.png')))}")
