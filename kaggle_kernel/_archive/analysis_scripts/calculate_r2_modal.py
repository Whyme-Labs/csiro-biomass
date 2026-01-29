"""
Calculate R² score on training data for Simple Robust Model (Modal version)
"""
import modal
app = modal.App("calculate-r2-training")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "torchvision", "timm", "opencv-python-headless", "pandas", "numpy", "tqdm", "scikit-learn")
)
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)

@app.function(image=image, gpu="T4", timeout=1800, volumes={"/data": vol})
def calculate_r2():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import timm
    import pandas as pd
    import numpy as np
    import cv2
    from pathlib import Path
    from tqdm import tqdm
    from sklearn.metrics import r2_score

    # Settings
    DATA_DIR = Path("/data")
    WEIGHTS_PATH = DATA_DIR / "simple_robust_final.pth"
    DEVICE = "cuda"
    IMAGE_SIZE = 384

    print(f"Device: {DEVICE}")

    # Simple 6-channel vegetation indices
    def compute_veg_indices(img):
        img_float = img.astype(np.float32) / 255.0
        R, G, B = img_float[:,:,0], img_float[:,:,1], img_float[:,:,2]
        eps = 1e-6
        exg = np.clip((2*G - R - B + 1) / 2, 0, 1)
        vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
        gli = np.clip(((2*G - R - B) / (2*G + R + B + eps) + 1) / 2, 0, 1)
        return np.stack([R, G, B, exg, vari, gli], axis=-1)

    MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5])
    STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25])

    def process_image(img_path):
        """Process image without TTA for faster evaluation"""
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
        img_6ch = compute_veg_indices(img)
        img_6ch = (img_6ch - MEAN) / STD
        img_6ch = np.transpose(img_6ch, (2, 0, 1)).astype(np.float32)
        return torch.tensor(img_6ch)

    # Simple model with strong regularization
    class SimpleRobustModel(nn.Module):
        def __init__(self, in_channels=6):
            super().__init__()
            self.backbone = timm.create_model("convnext_base.fb_in22k_ft_in1k_384", pretrained=False, num_classes=0, in_chans=3)

            # Modify first conv for 6 channels
            old_conv = self.backbone.stem[0]
            new_conv = nn.Conv2d(in_channels, old_conv.out_channels, old_conv.kernel_size, old_conv.stride, old_conv.padding)
            self.backbone.stem[0] = new_conv

            # Get feature dim
            with torch.no_grad():
                dummy = torch.zeros(1, in_channels, IMAGE_SIZE, IMAGE_SIZE)
                feat_dim = self.backbone(dummy).shape[1]

            # Simple head with strong dropout
            self.head = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(feat_dim, 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, 3)
            )

        def forward(self, x):
            feat = self.backbone(x)
            out = self.head(feat)
            return F.softplus(out)  # Ensure positive outputs

    # Load model
    print("Loading model...")
    model = SimpleRobustModel().to(DEVICE)
    ckpt = torch.load(WEIGHTS_PATH, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Model loaded: train_loss={ckpt['train_loss']:.4f}, CV mean={ckpt['cv_mean']:.4f}")

    # Load training data
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    print(f"\nLoaded {len(train_df)} training samples from {train_df['image_path'].nunique()} images")

    # Get unique images and their targets
    image_targets = {}
    for _, row in train_df.iterrows():
        img_path = row["image_path"]
        if img_path not in image_targets:
            image_targets[img_path] = {}
        image_targets[img_path][row["target_name"]] = row["target"]

    # Run inference on all training images
    print("\nRunning inference on training data...")
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for img_path in tqdm(image_targets.keys(), desc="Inference"):
            full_path = DATA_DIR / img_path

            # Get prediction
            img_tensor = process_image(full_path).unsqueeze(0).to(DEVICE)
            pred = model(img_tensor).cpu().numpy()[0]

            # Get targets
            targets = image_targets[img_path]
            y = np.array([
                targets.get("Dry_Green_g", 0),
                targets.get("Dry_Dead_g", 0),
                targets.get("Dry_Clover_g", 0),
            ])

            all_preds.append(pred)
            all_targets.append(y)

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    # Calculate R² for each target
    target_names = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g"]
    print("\n" + "="*60)
    print("R² SCORES ON TRAINING DATA")
    print("="*60)

    r2_scores = []
    for i, name in enumerate(target_names):
        r2 = r2_score(all_targets[:, i], all_preds[:, i])
        r2_scores.append(r2)
        print(f"{name}: R² = {r2:.4f}")

    # Calculate derived targets
    pred_gdm = all_preds[:, 0] + all_preds[:, 2]  # Green + Clover
    pred_total = all_preds[:, 0] + all_preds[:, 1] + all_preds[:, 2]  # Green + Dead + Clover
    target_gdm = all_targets[:, 0] + all_targets[:, 2]
    target_total = all_targets[:, 0] + all_targets[:, 1] + all_targets[:, 2]

    r2_gdm = r2_score(target_gdm, pred_gdm)
    r2_total = r2_score(target_total, pred_total)
    print(f"GDM_g: R² = {r2_gdm:.4f}")
    print(f"Dry_Total_g: R² = {r2_total:.4f}")

    # Overall R² (all 5 targets combined like competition)
    all_pred_flat = np.concatenate([all_preds[:, 0], all_preds[:, 1], all_preds[:, 2], pred_gdm, pred_total])
    all_target_flat = np.concatenate([all_targets[:, 0], all_targets[:, 1], all_targets[:, 2], target_gdm, target_total])
    overall_r2 = r2_score(all_target_flat, all_pred_flat)

    print("\n" + "-"*60)
    print(f"OVERALL R² (all 5 targets): {overall_r2:.4f}")
    print("-"*60)

    # Show prediction statistics
    print("\nPrediction Statistics:")
    print(f"{'Target':<15} {'Mean Pred':<12} {'Mean Actual':<12} {'Std Pred':<12} {'Std Actual':<12}")
    for i, name in enumerate(target_names):
        print(f"{name:<15} {all_preds[:, i].mean():<12.2f} {all_targets[:, i].mean():<12.2f} {all_preds[:, i].std():<12.2f} {all_targets[:, i].std():<12.2f}")

    return {
        "r2_scores": {name: r2_scores[i] for i, name in enumerate(target_names)},
        "r2_gdm": r2_gdm,
        "r2_total": r2_total,
        "overall_r2": overall_r2
    }

if __name__ == "__main__":
    with app.run():
        result = calculate_r2.remote()
        print(f"\nResult: {result}")
