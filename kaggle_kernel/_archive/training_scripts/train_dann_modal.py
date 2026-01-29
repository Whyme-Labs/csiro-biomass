"""
Domain Adversarial Neural Network (DANN) for Biomass Prediction
================================================================
Uses gradient reversal to learn state-invariant features.

The model learns to:
1. Predict biomass accurately (main task)
2. NOT be able to predict which state an image is from (adversarial)

This forces the backbone to learn features that generalize across states.
"""
import modal

app = modal.App("train-biomass-dann")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch", "torchvision", "timm",
        "opencv-python-headless", "pandas", "numpy", "tqdm",
        "scikit-learn", "albumentations"
    )
)
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)


@app.function(image=image, gpu="A100", timeout=21600, volumes={"/data": vol})
def train_dann():
    import torch
    import torch.nn as nn
    from torch.autograd import Function
    import timm
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from tqdm import tqdm
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import r2_score
    import albumentations as A
    import gc

    DATA_DIR = Path("/data")
    DEVICE = "cuda"
    IMAGE_SIZE = 384

    # Load training data
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    print(f"Loaded {len(train_df)} training samples")

    pivot_df = train_df.pivot_table(
        index=["image_path"], columns="target_name", values="target"
    ).reset_index()

    images_df = train_df.drop_duplicates('image_path')[['image_path', 'State', 'Species']].reset_index(drop=True)
    merged_df = pd.merge(images_df, pivot_df, on='image_path')

    unique_images = merged_df["image_path"].tolist()
    groups = merged_df["State"].values

    # Create state to index mapping
    state_to_idx = {state: idx for idx, state in enumerate(np.unique(groups))}
    state_labels = np.array([state_to_idx[s] for s in groups])
    num_states = len(state_to_idx)

    print(f"Unique images: {len(unique_images)}")
    print(f"States: {state_to_idx}")

    def weighted_r2_score(y_true, y_pred, verbose=False):
        """Competition weighted R² in log space"""
        y_true_log = np.log1p(y_true)
        y_pred_log = np.log1p(np.clip(y_pred, 0, None))

        target_names = ["Green", "Dead", "Clover", "GDM", "Total"]
        weights = [0.1, 0.1, 0.1, 0.2, 0.5]

        individual_r2 = []
        weighted_r2 = 0
        for i, (name, w) in enumerate(zip(target_names, weights)):
            r2 = r2_score(y_true_log[:, i], y_pred_log[:, i])
            individual_r2.append(r2)
            weighted_r2 += w * r2

        if verbose:
            print(f"    Per-target R² (log-space):")
            for name, r2, w in zip(target_names, individual_r2, weights):
                print(f"      {name}: {r2:.4f} (weight={w})")
            print(f"    Weighted R²: {weighted_r2:.4f}")

        return weighted_r2, individual_r2

    class GradientReversalFunction(Function):
        """
        Gradient Reversal Layer - the key to DANN.
        Forward: identity
        Backward: negate gradients and scale by lambda
        """
        @staticmethod
        def forward(ctx, x, lambda_):
            ctx.lambda_ = lambda_
            return x.clone()

        @staticmethod
        def backward(ctx, grads):
            return -ctx.lambda_ * grads, None

    class GradientReversalLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.lambda_ = 1.0

        def set_lambda(self, lambda_):
            self.lambda_ = lambda_

        def forward(self, x):
            return GradientReversalFunction.apply(x, self.lambda_)

    class DANNBiomassModel(nn.Module):
        """
        Domain Adversarial Neural Network for biomass prediction.

        Features:
        1. Shared backbone (ConvNeXt-Base)
        2. Biomass regression head (main task)
        3. Domain classifier with gradient reversal (adversarial)
        """
        def __init__(self, num_states=4):
            super().__init__()

            # Shared feature extractor
            self.backbone = timm.create_model(
                "convnext_base.fb_in22k_ft_in1k",
                pretrained=True,
                num_classes=0,  # Remove classification head
                drop_path_rate=0.2
            )
            feat_dim = self.backbone.num_features  # 1024 for ConvNeXt-Base
            print(f"Feature dimension: {feat_dim}")

            # Biomass regression head
            # Predicts: Total, GDM, Green (derive Dead and Clover)
            self.biomass_head = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(feat_dim, 512),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(512, 3)  # Total, GDM, Green
            )

            # Gradient Reversal Layer
            self.grl = GradientReversalLayer()

            # Domain classifier (predicts which state)
            self.domain_classifier = nn.Sequential(
                nn.Linear(feat_dim, 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, num_states)
            )

        def forward(self, x, return_domain=True):
            # Shared features
            features = self.backbone(x)

            # Biomass prediction (main task)
            biomass = self.biomass_head(features)

            if return_domain:
                # Domain prediction with gradient reversal
                reversed_features = self.grl(features)
                domain = self.domain_classifier(reversed_features)
                return biomass, domain
            else:
                return biomass

        def set_lambda(self, lambda_):
            """Set the gradient reversal strength"""
            self.grl.set_lambda(lambda_)

    # Augmentations
    MEAN = np.array([0.485, 0.456, 0.406])
    STD = np.array([0.229, 0.224, 0.225])

    train_transform = A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05, p=0.5),
        A.Normalize(mean=MEAN.tolist(), std=STD.tolist()),
    ])

    val_transform = A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.Normalize(mean=MEAN.tolist(), std=STD.tolist()),
    ])

    def load_image(img_path, transform):
        img = cv2.imread(str(DATA_DIR / img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        augmented = transform(image=img)
        img = augmented["image"]
        img = np.transpose(img, (2, 0, 1)).astype(np.float32)
        return torch.tensor(img)

    # Prepare targets
    y_targets = np.column_stack([
        merged_df["Dry_Total_g"].values,
        merged_df["GDM_g"].values,
        merged_df["Dry_Green_g"].values
    ])

    y_full = np.column_stack([
        merged_df["Dry_Green_g"].values,
        merged_df["Dry_Dead_g"].values,
        merged_df["Dry_Clover_g"].values,
        merged_df["GDM_g"].values,
        merged_df["Dry_Total_g"].values
    ])

    # GroupKFold by State
    gkfold = GroupKFold(n_splits=4)
    cv_scores = []
    all_train_indices = list(range(len(unique_images)))

    for fold, (train_idx, val_idx) in enumerate(gkfold.split(all_train_indices, groups=groups)):
        val_state = groups[val_idx[0]]
        train_states = set(groups[train_idx])
        print(f"\n{'='*60}")
        print(f"Fold {fold+1}/4: Validate on {val_state} ({len(val_idx)} images)")
        print(f"Train on: {train_states} ({len(train_idx)} images)")
        print("="*60)

        model = DANNBiomassModel(num_states=num_states).to(DEVICE)

        # Optimizer with differential learning rates
        optimizer = torch.optim.AdamW([
            {"params": model.backbone.parameters(), "lr": 1e-5},
            {"params": model.biomass_head.parameters(), "lr": 5e-4},
            {"params": model.domain_classifier.parameters(), "lr": 5e-4}
        ], weight_decay=0.05)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40)

        biomass_criterion = nn.HuberLoss()
        domain_criterion = nn.CrossEntropyLoss()

        best_val_r2 = -float("inf")
        best_model_state = None
        patience = 12
        patience_counter = 0

        train_idx_arr = np.array(train_idx)
        num_epochs = 50

        # Domain adaptation schedule: lambda increases during training
        # This implements curriculum learning for adversarial training
        def get_lambda(epoch, max_epochs):
            """Gradually increase lambda from 0 to 1"""
            p = epoch / max_epochs
            return 2.0 / (1.0 + np.exp(-10 * p)) - 1.0

        for epoch in range(num_epochs):
            model.train()

            # Set lambda for gradient reversal (curriculum)
            lambda_ = get_lambda(epoch, num_epochs)
            model.set_lambda(lambda_)

            train_biomass_loss = 0
            train_domain_loss = 0
            domain_correct = 0
            domain_total = 0

            np.random.shuffle(train_idx_arr)

            for i in range(0, len(train_idx_arr), 8):
                batch_idx = train_idx_arr[i:i+8]

                images = torch.stack([
                    load_image(unique_images[j], train_transform)
                    for j in batch_idx
                ]).to(DEVICE)

                biomass_targets = torch.tensor(y_targets[batch_idx], dtype=torch.float32).to(DEVICE)
                domain_targets = torch.tensor(state_labels[batch_idx], dtype=torch.long).to(DEVICE)

                optimizer.zero_grad()

                biomass_pred, domain_pred = model(images, return_domain=True)

                # Biomass loss (main task)
                loss_biomass = biomass_criterion(biomass_pred, biomass_targets)

                # Domain loss (adversarial - we want to CONFUSE the domain classifier)
                loss_domain = domain_criterion(domain_pred, domain_targets)

                # Total loss (GRL handles the sign flip for domain loss)
                loss = loss_biomass + 0.1 * loss_domain

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                train_biomass_loss += loss_biomass.item()
                train_domain_loss += loss_domain.item()

                # Track domain accuracy (lower is better - means features are state-invariant)
                domain_preds = domain_pred.argmax(dim=1)
                domain_correct += (domain_preds == domain_targets).sum().item()
                domain_total += len(batch_idx)

            scheduler.step()

            domain_acc = domain_correct / domain_total

            # Validation
            model.eval()
            val_preds = []

            with torch.no_grad():
                for i in range(0, len(val_idx), 8):
                    batch_idx = val_idx[i:i+8]

                    images = torch.stack([
                        load_image(unique_images[j], val_transform)
                        for j in batch_idx
                    ]).to(DEVICE)

                    outputs = model(images, return_domain=False).cpu().numpy()
                    val_preds.append(outputs)

            val_preds = np.vstack(val_preds)

            # Derive all 5 targets
            pred_total = np.clip(val_preds[:, 0], 0, None)
            pred_gdm = np.clip(val_preds[:, 1], 0, None)
            pred_green = np.clip(val_preds[:, 2], 0, None)
            pred_clover = np.clip(pred_gdm - pred_green, 0, None)
            pred_dead = np.clip(pred_total - pred_gdm, 0, None)

            y_pred_full = np.column_stack([pred_green, pred_dead, pred_clover, pred_gdm, pred_total])
            y_val = y_full[val_idx]

            val_r2, _ = weighted_r2_score(y_val, y_pred_full, verbose=(epoch % 5 == 0))

            if epoch % 5 == 0:
                n_batches = len(train_idx_arr) // 8
                print(f"  Epoch {epoch+1}: biomass_loss={train_biomass_loss/n_batches:.4f}, "
                      f"domain_loss={train_domain_loss/n_batches:.4f}, "
                      f"domain_acc={domain_acc:.2%}, λ={lambda_:.3f}, val_R²={val_r2:.4f}")

            if val_r2 > best_val_r2:
                best_val_r2 = val_r2
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break

        cv_scores.append(best_val_r2)
        print(f"\n  Fold {fold+1} ({val_state}) Best Weighted R²: {best_val_r2:.4f}")

        # Save model
        save_path = DATA_DIR / f"dann_fold{fold}_{val_state}.pth"
        torch.save(best_model_state, save_path)
        print(f"  Saved model to {save_path}")

        del model, best_model_state
        gc.collect()
        torch.cuda.empty_cache()

    print("\n" + "="*60)
    print("DANN MODEL CV RESULTS")
    print("="*60)
    state_names = ['Tas', 'Vic', 'NSW', 'WA']
    for fold, (score, state) in enumerate(zip(cv_scores, state_names)):
        print(f"  Fold {fold+1} ({state}): {score:.4f}")

    cv_mean = np.mean(cv_scores)
    cv_std = np.std(cv_scores)
    print(f"\nGrouped CV: {cv_mean:.4f} ± {cv_std:.4f}")

    # Compare to previous results
    print("\n" + "="*60)
    print("COMPARISON TO BASELINE")
    print("="*60)
    print("ConvNeXt-Base (no DANN):")
    print("  Tas: 0.36, Vic: 0.51, NSW: -5.97, WA: 0.30")
    print("  Mean: -1.20")
    print(f"\nDANN (state-invariant):")
    for fold, (score, state) in enumerate(zip(cv_scores, state_names)):
        print(f"  {state}: {score:.4f}")
    print(f"  Mean: {cv_mean:.4f}")

    vol.commit()

    return {"cv_mean": cv_mean, "cv_std": cv_std, "fold_scores": cv_scores}


if __name__ == "__main__":
    with app.run():
        result = train_dann.remote()
        print(f"\nFinal: {result}")
