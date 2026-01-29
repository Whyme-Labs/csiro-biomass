"""
Train Ridge Regression on DINOv2 Embeddings
============================================
No GPU required - trains on CPU using sklearn.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
import pickle
from pathlib import Path

DATA_DIR = Path("/tmp/dinov2_data")
OUTPUT_DIR = Path("/tmp/dinov2_ridge_models")
OUTPUT_DIR.mkdir(exist_ok=True)

TARGET_NAMES = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]

print("=" * 60)
print("DINOv2 + Ridge Regression Training")
print("=" * 60)

# Load embeddings
print("\nLoading embeddings...")
data = np.load(DATA_DIR / "dinov2_embeddings.npz", allow_pickle=True)
train_embeddings = data["train_embeddings"].item()
train_targets = data["train_targets"].item()

# Prepare training data
print("\nPreparing training data...")
image_paths = list(train_embeddings.keys())
n_samples = len(image_paths)
embedding_dim = 768

X = np.zeros((n_samples, embedding_dim))
Y = np.zeros((n_samples, 5))

for i, img_path in enumerate(image_paths):
    X[i] = train_embeddings[img_path]
    targets = train_targets[img_path]
    for j, target_name in enumerate(TARGET_NAMES):
        Y[i, j] = targets[target_name]

print(f"X shape: {X.shape}")
print(f"Y shape: {Y.shape}")

# Kaggle metric: R² in log1p space
def kaggle_r2_score(y_true, y_pred):
    """Compute R² in log(1+y) space."""
    y_true_log = np.log1p(y_true)
    y_pred_log = np.log1p(np.clip(y_pred, 0, None))
    return r2_score(y_true_log, y_pred_log)

# Train with cross-validation
print("\n" + "=" * 60)
print("Cross-Validation (5-Fold)")
print("=" * 60)

kfold = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = {name: [] for name in TARGET_NAMES}
cv_scores["mean"] = []

oof_predictions = np.zeros_like(Y)

# Try different alpha values
alphas = [0.1, 1.0, 10.0, 100.0, 1000.0]
best_alpha = 1.0
best_cv_score = -np.inf

print("\nSearching for best alpha...")
for alpha in alphas:
    fold_scores = []
    for train_idx, val_idx in kfold.split(X):
        X_train, X_val = X[train_idx], X[val_idx]
        Y_train, Y_val = Y[train_idx], Y[val_idx]

        # Train in log space for better metric alignment
        Y_train_log = np.log1p(Y_train)

        model = Ridge(alpha=alpha)
        model.fit(X_train, Y_train_log)

        Y_pred_log = model.predict(X_val)
        Y_pred = np.expm1(Y_pred_log)

        scores = [kaggle_r2_score(Y_val[:, j], Y_pred[:, j]) for j in range(5)]
        fold_scores.append(np.mean(scores))

    mean_cv = np.mean(fold_scores)
    print(f"  alpha={alpha}: CV R² = {mean_cv:.4f}")

    if mean_cv > best_cv_score:
        best_cv_score = mean_cv
        best_alpha = alpha

print(f"\nBest alpha: {best_alpha} (CV R² = {best_cv_score:.4f})")

# Final training with best alpha
print("\n" + "=" * 60)
print(f"Final Training (alpha={best_alpha})")
print("=" * 60)

models = []
for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(X)):
    X_train, X_val = X[train_idx], X[val_idx]
    Y_train, Y_val = Y[train_idx], Y[val_idx]

    # Train in log space
    Y_train_log = np.log1p(Y_train)

    model = Ridge(alpha=best_alpha)
    model.fit(X_train, Y_train_log)

    # Predict validation
    Y_pred_log = model.predict(X_val)
    Y_pred = np.expm1(Y_pred_log)
    Y_pred = np.clip(Y_pred, 0, None)

    # Apply constraints
    Y_pred[:, 3] = Y_pred[:, 0] + Y_pred[:, 2]  # GDM = Green + Clover
    Y_pred[:, 4] = Y_pred[:, 0] + Y_pred[:, 1] + Y_pred[:, 2]  # Total = Green + Dead + Clover

    oof_predictions[val_idx] = Y_pred
    models.append(model)

    # Compute fold scores
    fold_scores = []
    for j, name in enumerate(TARGET_NAMES):
        score = kaggle_r2_score(Y_val[:, j], Y_pred[:, j])
        fold_scores.append(score)

    print(f"\nFold {fold_idx + 1}:")
    for j, name in enumerate(TARGET_NAMES):
        print(f"  {name}: R² = {fold_scores[j]:.4f}")
    print(f"  Mean: {np.mean(fold_scores):.4f}")

# Overall OOF scores
print("\n" + "=" * 60)
print("Out-of-Fold Scores")
print("=" * 60)

overall_scores = []
for j, name in enumerate(TARGET_NAMES):
    score = kaggle_r2_score(Y[:, j], oof_predictions[:, j])
    overall_scores.append(score)
    print(f"  {name}: R² = {score:.4f}")

mean_score = np.mean(overall_scores)
print(f"\n  OVERALL MEAN: R² = {mean_score:.4f}")

# Save models
print("\nSaving models...")
for i, model in enumerate(models):
    with open(OUTPUT_DIR / f"ridge_fold{i}.pkl", "wb") as f:
        pickle.dump(model, f)
    print(f"  Saved ridge_fold{i}.pkl")

# Save metadata
metadata = {
    "alpha": best_alpha,
    "cv_score": best_cv_score,
    "oof_mean_r2": mean_score,
    "target_names": TARGET_NAMES,
    "n_folds": 5
}
with open(OUTPUT_DIR / "metadata.pkl", "wb") as f:
    pickle.dump(metadata, f)
print("  Saved metadata.pkl")

# Also train on FULL data for submission
print("\n" + "=" * 60)
print("Training Full Model (for submission)")
print("=" * 60)

Y_log = np.log1p(Y)
full_model = Ridge(alpha=best_alpha)
full_model.fit(X, Y_log)

with open(OUTPUT_DIR / "ridge_fulldata.pkl", "wb") as f:
    pickle.dump(full_model, f)
print("  Saved ridge_fulldata.pkl")

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"  OOF Mean R²: {mean_score:.4f}")
print(f"  Best alpha: {best_alpha}")
print(f"  Models saved to: {OUTPUT_DIR}")
print("\nDone!")
