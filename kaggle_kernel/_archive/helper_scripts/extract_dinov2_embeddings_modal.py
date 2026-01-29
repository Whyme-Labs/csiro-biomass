"""
Extract DINOv2 Embeddings on Modal
==================================
Extracts DINOv2 embeddings from all training and test images.
These embeddings can then be used for Ridge regression (no GPU needed).
"""
import modal

app = modal.App("dinov2-embeddings")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install("opencv-python-headless", "pandas", "numpy<2", "tqdm", "timm")
)

vol = modal.Volume.from_name("biomass-data", create_if_missing=True)


@app.function(
    image=image,
    gpu="A100",
    timeout=3600,
    volumes={"/data": vol}
)
def extract_embeddings():
    """Extract DINOv2 embeddings from all images."""
    import torch
    import torch.nn as nn
    import numpy as np
    import pandas as pd
    import cv2
    from pathlib import Path
    from tqdm import tqdm

    DATA_DIR = Path("/data")
    DEVICE = "cuda"
    IMAGE_SIZE = 518  # DINOv2 optimal size (14x37 patches)

    print("=" * 60)
    print("DINOv2 Embedding Extraction")
    print("=" * 60)

    # Load DINOv2 model
    print("\nLoading DINOv2...")
    model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14_reg')
    model = model.to(DEVICE)
    model.eval()
    print("DINOv2 loaded!")

    # ImageNet normalization for DINOv2
    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(DEVICE)
    STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(DEVICE)

    def preprocess_image(img_path):
        """Load and preprocess image for DINOv2."""
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
        img = img.astype(np.float32) / 255.0
        img = torch.tensor(img).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
        img = (img - MEAN) / STD
        return img

    def extract_embedding(img_tensor):
        """Extract DINOv2 embedding."""
        with torch.no_grad():
            # Get CLS token (global representation)
            features = model(img_tensor)
            return features.cpu().numpy().squeeze()

    # Load training data
    print("\nLoading training data...")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    unique_train = train_df[["image_path"]].drop_duplicates()
    print(f"Training images: {len(unique_train)}")

    # Extract training embeddings
    print("\nExtracting training embeddings...")
    train_embeddings = {}
    train_targets = {}

    for _, row in tqdm(unique_train.iterrows(), total=len(unique_train)):
        img_path = row["image_path"]
        full_path = DATA_DIR / img_path

        img_tensor = preprocess_image(full_path)
        embedding = extract_embedding(img_tensor)
        train_embeddings[img_path] = embedding

        # Get targets for this image
        img_rows = train_df[train_df["image_path"] == img_path]
        targets = {}
        for _, img_row in img_rows.iterrows():
            targets[img_row["target_name"]] = img_row["target"]
        train_targets[img_path] = targets

    # Load test data
    print("\nLoading test data...")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    unique_test = test_df[["image_path"]].drop_duplicates()
    print(f"Test images: {len(unique_test)}")

    # Extract test embeddings
    print("\nExtracting test embeddings...")
    test_embeddings = {}

    for _, row in tqdm(unique_test.iterrows(), total=len(unique_test)):
        img_path = row["image_path"]
        full_path = DATA_DIR / img_path

        img_tensor = preprocess_image(full_path)
        embedding = extract_embedding(img_tensor)
        test_embeddings[img_path] = embedding

    # Save embeddings
    print("\nSaving embeddings...")
    np.savez(
        DATA_DIR / "dinov2_embeddings.npz",
        train_embeddings=train_embeddings,
        train_targets=train_targets,
        test_embeddings=test_embeddings,
        embedding_dim=768  # DINOv2 ViT-B dimension
    )
    vol.commit()

    print(f"\nSaved to {DATA_DIR / 'dinov2_embeddings.npz'}")
    print(f"Training embeddings: {len(train_embeddings)}")
    print(f"Test embeddings: {len(test_embeddings)}")
    print(f"Embedding dimension: 768")

    return {
        "n_train": len(train_embeddings),
        "n_test": len(test_embeddings),
        "embedding_dim": 768
    }


@app.local_entrypoint()
def main():
    result = extract_embeddings.remote()
    print("\nEmbedding extraction complete!")
    print(f"Results: {result}")
