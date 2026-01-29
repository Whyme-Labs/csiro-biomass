"""
CSIRO Biomass Prediction using RGB+Mask EfficientNet.
End-to-end learning with segmentation guidance.

Architecture:
- U-Net segmenter generates 3-channel mask (grass, clover, dead)
- RGB (3ch) + Mask (3ch) = 6-channel input to EfficientNet-B3
- Predicts Green, Dead, Clover directly
"""

import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm
import timm

# ===== Configuration =====
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/csiro-rgb-mask-weights")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 384

print(f"Device: {DEVICE}")


def create_fallback_submission(data_dir, error_msg="Unknown error"):
    """Create a simple baseline submission using training data means."""
    print(f"\n*** FALLBACK MODE: {error_msg} ***")

    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    target_means = {}
    for target in ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "Dry_Total_g", "GDM_g"]:
        target_rows = train_df[train_df["sample_id"].str.contains(target)]
        target_means[target] = target_rows["target"].mean() if len(target_rows) > 0 else 10.0

    print(f"Training means: {target_means}")

    submission_rows = []
    for _, row in test_df.iterrows():
        sample_id = row["sample_id"]
        target_name = row["target_name"]
        submission_rows.append({
            "sample_id": sample_id,
            "target": target_means.get(target_name, 10.0),
        })

    submission = pd.DataFrame(submission_rows)
    submission.to_csv("submission.csv", index=False)
    print(f"Fallback submission saved! Shape: {submission.shape}")
    return submission


try:
    # ===== U-Net Architecture (for mask generation) =====
    class Conv2dReLU(nn.Sequential):
        def __init__(self, in_channels, out_channels, kernel_size, padding=0, stride=1, use_batchnorm=True):
            conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=not use_batchnorm)
            relu = nn.ReLU(inplace=True)
            if use_batchnorm:
                bn = nn.BatchNorm2d(out_channels)
                super().__init__(conv, bn, relu)
            else:
                super().__init__(conv, relu)

    class DecoderBlock(nn.Module):
        def __init__(self, in_channels, skip_channels, out_channels, use_batchnorm=True):
            super().__init__()
            self.conv1 = Conv2dReLU(in_channels + skip_channels, out_channels, kernel_size=3, padding=1, use_batchnorm=use_batchnorm)
            self.conv2 = Conv2dReLU(out_channels, out_channels, kernel_size=3, padding=1, use_batchnorm=use_batchnorm)

        def forward(self, x, skip=None):
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            if skip is not None:
                x = torch.cat([x, skip], dim=1)
            x = self.conv1(x)
            x = self.conv2(x)
            return x

    class UnetDecoder(nn.Module):
        def __init__(self, encoder_channels, decoder_channels, n_blocks=5, use_batchnorm=True):
            super().__init__()
            encoder_channels = encoder_channels[::-1]
            head_channels = encoder_channels[0]
            in_channels = [head_channels] + list(decoder_channels[:-1])
            skip_channels = list(encoder_channels[1:]) + [0]
            out_channels = decoder_channels
            self.blocks = nn.ModuleList([
                DecoderBlock(in_ch, skip_ch, out_ch, use_batchnorm=use_batchnorm)
                for in_ch, skip_ch, out_ch in zip(in_channels, skip_channels, out_channels)
            ])

        def forward(self, features):
            features = features[::-1]
            x = features[0]
            skips = features[1:]
            for i, block in enumerate(self.blocks):
                skip = skips[i] if i < len(skips) else None
                x = block(x, skip)
            return x

    class SegmentationHead(nn.Sequential):
        def __init__(self, in_channels, out_channels, kernel_size=3, upsampling=1):
            conv2d = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2)
            upsampling = nn.UpsamplingBilinear2d(scale_factor=upsampling) if upsampling > 1 else nn.Identity()
            super().__init__(conv2d, upsampling)

    class UnetWithTimm(nn.Module):
        def __init__(self, encoder_name="efficientnet_b0", in_channels=3, classes=3, encoder_weights="imagenet"):
            super().__init__()
            self.encoder = timm.create_model(
                encoder_name,
                pretrained=(encoder_weights is not None),
                features_only=True,
                in_chans=in_channels,
            )
            encoder_channels = self.encoder.feature_info.channels()
            encoder_channels = [in_channels] + encoder_channels
            decoder_channels = (256, 128, 64, 32, 16)
            self.decoder = UnetDecoder(
                encoder_channels=encoder_channels,
                decoder_channels=decoder_channels,
                n_blocks=5,
                use_batchnorm=True,
            )
            self.segmentation_head = SegmentationHead(
                in_channels=decoder_channels[-1],
                out_channels=classes,
                kernel_size=3,
                upsampling=1,
            )

        def forward(self, x):
            features = self.encoder(x)
            features = [x] + features
            decoder_output = self.decoder(features)
            masks = self.segmentation_head(decoder_output)
            return masks

    # ===== RGB+Mask EfficientNet Model =====
    class RGBMaskModel(nn.Module):
        def __init__(self, backbone="efficientnet_b3", num_input_channels=6):
            super().__init__()
            self.backbone = timm.create_model(
                backbone,
                pretrained=False,  # No pretrained weights needed at inference
                in_chans=num_input_channels,
                num_classes=0,
                global_pool="avg",
            )
            self.feat_dim = self.backbone.num_features

            self.head = nn.Sequential(
                nn.Linear(self.feat_dim, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(512, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(128, 3),  # Green, Dead, Clover
            )

        def forward(self, x):
            features = self.backbone(x)
            z = self.head(features)
            primitives = F.softplus(z)  # Ensure positive outputs
            return primitives

    # ===== Load Models =====
    print("\nLoading U-Net segmenter...")
    unet = UnetWithTimm(encoder_name="efficientnet_b0", in_channels=3, classes=3, encoder_weights=None)
    unet_checkpoint = torch.load(WEIGHTS_DIR / "segmenter_v2_best.pth", map_location=DEVICE, weights_only=False)
    unet.load_state_dict(unet_checkpoint["model_state_dict"])
    unet = unet.to(DEVICE)
    unet.eval()
    print(f"U-Net loaded! Val IoU: {unet_checkpoint.get('val_iou', 'N/A')}")

    print("\nLoading RGB+Mask model...")
    model = RGBMaskModel(backbone="efficientnet_b3", num_input_channels=6)
    checkpoint = torch.load(WEIGHTS_DIR / "rgb_mask_best.pth", map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()
    print(f"RGB+Mask model loaded! Val Loss: {checkpoint.get('val_loss', 'N/A'):.4f}")

    # ===== Load Test Data =====
    print("\nLoading test data...")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    print(f"Test samples: {len(test_df)}")

    # Group by image
    test_images = test_df.groupby("image_path").first().reset_index()
    print(f"Unique test images: {len(test_images)}")

    # ===== Normalization =====
    MEAN = np.array([0.485, 0.456, 0.406])
    STD = np.array([0.229, 0.224, 0.225])

    @torch.no_grad()
    def predict_image(image_path, unet_model, rgb_mask_model):
        """Predict biomass values for a single image."""
        # Load and preprocess image
        img = cv2.imread(str(image_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        # Normalize for U-Net
        img_norm = img.astype(np.float32) / 255.0
        img_norm_tensor = (img_norm - MEAN) / STD
        img_tensor = torch.from_numpy(img_norm_tensor).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE)

        # Generate mask
        logits = unet_model(img_tensor)
        mask = torch.sigmoid(logits)[0].cpu().numpy().transpose(1, 2, 0)  # (H, W, 3)

        # Prepare 6-channel input
        combined = np.concatenate([img_norm_tensor, mask], axis=2)  # (H, W, 6)
        combined_tensor = torch.from_numpy(combined).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE)

        # Predict
        primitives = rgb_mask_model(combined_tensor)[0].cpu().numpy()
        green, dead, clover = primitives[0], primitives[1], primitives[2]

        return {
            "Dry_Green_g": float(green),
            "Dry_Dead_g": float(dead),
            "Dry_Clover_g": float(clover),
            "Dry_Total_g": float(green + dead + clover),
            "GDM_g": float(green + clover),
        }

    # ===== Generate Predictions =====
    print("\nGenerating predictions...")
    predictions = {}

    for idx, row in tqdm(test_images.iterrows(), total=len(test_images), desc="Processing images"):
        image_path = DATA_DIR / row["image_path"]

        if not image_path.exists():
            print(f"Warning: Image not found: {image_path}")
            predictions[row["image_path"]] = {k: 10.0 for k in ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "Dry_Total_g", "GDM_g"]}
            continue

        try:
            preds = predict_image(image_path, unet, model)
            predictions[row["image_path"]] = preds
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            predictions[row["image_path"]] = {k: 10.0 for k in ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "Dry_Total_g", "GDM_g"]}

    # ===== Create Submission =====
    print("\nCreating submission...")
    submission_rows = []

    for _, row in test_df.iterrows():
        sample_id = row["sample_id"]
        target_name = row["target_name"]
        image_path = row["image_path"]

        if image_path in predictions:
            pred_value = predictions[image_path].get(target_name, 10.0)
        else:
            pred_value = 10.0

        submission_rows.append({
            "sample_id": sample_id,
            "target": pred_value,
        })

    submission = pd.DataFrame(submission_rows)
    submission.to_csv("submission.csv", index=False)

    print(f"\nSubmission saved! Shape: {submission.shape}")
    print(submission.head(10))

    # Print statistics
    print("\n=== Prediction Statistics ===")
    for target in ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "Dry_Total_g", "GDM_g"]:
        target_preds = submission[submission["sample_id"].str.contains(target)]["target"]
        print(f"{target}: mean={target_preds.mean():.2f}, std={target_preds.std():.2f}, min={target_preds.min():.2f}, max={target_preds.max():.2f}")

except Exception as e:
    import traceback
    print(f"\n*** ERROR: {e} ***")
    traceback.print_exc()
    create_fallback_submission(DATA_DIR, str(e))
