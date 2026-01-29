"""
Domain Gap Analysis: CSIRO vs GrassClover
==========================================
Quick sanity check before CPT:
- If domains already overlap well → CPT won't help much
- If domains are very different → CPT should help adapt features

Metrics:
1. t-SNE/UMAP visualization
2. MMD (Maximum Mean Discrepancy) - measures distribution distance
3. Nearest neighbor cross-domain accuracy
"""

import modal
import os

app = modal.App("domain-gap-analysis")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

hf_secret = modal.Secret.from_name("huggingface-secret")

# Kaggle secret is optional - only needed if GrassClover not already downloaded
# We'll check for it at runtime instead of import time

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "git", "unzip")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "transformers>=4.56.0", "opencv-python-headless",
        "pandas", "numpy<2", "tqdm", "scikit-learn",
        "matplotlib", "seaborn", "umap-learn",
        "huggingface_hub", "kaggle"
    )
)


@app.function(
    image=image,
    gpu="A100",
    timeout=3600,  # 1 hour
    volumes={DATA_DIR: vol},
    secrets=[hf_secret]
)
def analyze_domain_gap():
    import torch
    import torch.nn.functional as F
    import cv2
    import numpy as np
    import pandas as pd
    from pathlib import Path
    from tqdm import tqdm
    from transformers import AutoModel
    from sklearn.manifold import TSNE
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.metrics import accuracy_score
    import matplotlib.pyplot as plt
    import subprocess
    import json
    import os
    import warnings
    warnings.filterwarnings("ignore")

    # Try to import umap, fall back to t-SNE only if not available
    try:
        import umap
        HAS_UMAP = True
    except ImportError:
        HAS_UMAP = False
        print("UMAP not available, using t-SNE only")

    from huggingface_hub import login
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)
    output_dir = data_path / "domain_analysis"
    output_dir.mkdir(exist_ok=True)

    print("=" * 60)
    print("DOMAIN GAP ANALYSIS: CSIRO vs GrassClover")
    print("=" * 60)

    # =========================================
    # Download GrassClover if needed
    # =========================================
    grassclover_dir = data_path / "grassclover"
    grassclover_available = False

    if grassclover_dir.exists() and any(grassclover_dir.rglob("*.jpg")):
        grassclover_available = True
        print(f"GrassClover already available at {grassclover_dir}")
    elif grassclover_dir.exists() and any(grassclover_dir.rglob("*.png")):
        grassclover_available = True
        print(f"GrassClover already available at {grassclover_dir}")
    else:
        # Try to download if Kaggle credentials are available
        kaggle_username = os.environ.get("KAGGLE_USERNAME", "")
        kaggle_key = os.environ.get("KAGGLE_KEY", "")

        if kaggle_username and kaggle_key:
            print("\n=== Downloading GrassClover from Kaggle ===")
            grassclover_dir.mkdir(exist_ok=True)

            kaggle_dir = Path.home() / ".kaggle"
            kaggle_dir.mkdir(exist_ok=True)
            kaggle_json = kaggle_dir / "kaggle.json"
            kaggle_json.write_text(json.dumps({
                "username": kaggle_username,
                "key": kaggle_key
            }))
            os.chmod(kaggle_json, 0o600)

            result = subprocess.run(
                ["kaggle", "datasets", "download", "-d", "usharengaraju/grassclover-dataset",
                 "-p", str(grassclover_dir), "--unzip"],
                capture_output=True, text=True
            )
            if result.returncode == 0:
                grassclover_available = True
                vol.commit()
            else:
                print(f"Kaggle download failed: {result.stderr}")
        else:
            print("\n⚠️  Kaggle credentials not available and GrassClover not found")
            print("   Will analyze CSIRO features only (still useful for baseline)")

    if not grassclover_available:
        print("\n" + "=" * 60)
        print("RUNNING IN CSIRO-ONLY MODE")
        print("=" * 60)
        print("Without GrassClover, we can still analyze:")
        print("  1. CSIRO feature distribution")
        print("  2. Intra-domain variability (as baseline)")
        print("  3. State-based domain gaps within CSIRO")
        print("=" * 60)

    # =========================================
    # Collect image paths
    # =========================================
    print("\n=== Collecting image paths ===")

    # CSIRO images
    train_df = pd.read_csv(data_path / "train.csv")
    csiro_paths = []
    csiro_states = []
    for img_path in train_df["image_path"].unique():
        full_path = data_path / img_path
        if full_path.exists():
            csiro_paths.append(full_path)
            # Get state for this image
            state = train_df[train_df["image_path"] == img_path]["State"].iloc[0]
            csiro_states.append(state)
    print(f"CSIRO images: {len(csiro_paths)}")
    print(f"CSIRO states: {pd.Series(csiro_states).value_counts().to_dict()}")

    # GrassClover images (if available)
    grassclover_paths = []
    if grassclover_available:
        for ext in ["*.jpg", "*.png", "*.jpeg"]:
            grassclover_paths.extend(list(grassclover_dir.rglob(ext)))
        # Filter out masks
        grassclover_paths = [p for p in grassclover_paths
                            if 'mask' not in p.name.lower() and 'label' not in p.name.lower()]
        print(f"GrassClover images: {len(grassclover_paths)}")

        # Sample GrassClover to match CSIRO size (for fair comparison)
        if len(grassclover_paths) > len(csiro_paths) * 2:
            np.random.seed(42)
            sample_size = min(len(grassclover_paths), len(csiro_paths) * 2)
            grassclover_paths = list(np.random.choice(grassclover_paths, sample_size, replace=False))
            print(f"Sampled GrassClover to: {len(grassclover_paths)}")

    # =========================================
    # Load DINOv3 model (frozen)
    # =========================================
    print("\n=== Loading DINOv3 ViT-L ===")
    model = AutoModel.from_pretrained(
        "facebook/dinov3-vitl16-pretrain-lvd1689m",
        torch_dtype=torch.float32,
    ).to(device)
    model.eval()

    # Freeze all
    for param in model.parameters():
        param.requires_grad = False

    print(f"Model loaded, embed_dim: {model.config.hidden_size}")

    # =========================================
    # Extract features
    # =========================================
    def extract_features(image_paths, desc="Extracting"):
        features = []
        batch_size = 16
        img_size = 224  # Standard for quick analysis

        for i in tqdm(range(0, len(image_paths), batch_size), desc=desc):
            batch_paths = image_paths[i:i+batch_size]
            batch_imgs = []

            for path in batch_paths:
                img = cv2.imread(str(path))
                if img is None:
                    # Skip failed images
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (img_size, img_size))
                img = img.astype(np.float32) / 255.0
                img = (img - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
                img = torch.from_numpy(img.transpose(2, 0, 1)).float()
                batch_imgs.append(img)

            if len(batch_imgs) == 0:
                continue

            batch = torch.stack(batch_imgs).to(device)

            with torch.no_grad():
                outputs = model(batch)
                # Use CLS token
                cls_features = outputs.last_hidden_state[:, 0].cpu().numpy()
                features.append(cls_features)

        return np.concatenate(features, axis=0)

    print("\n=== Extracting CSIRO features ===")
    csiro_features = extract_features(csiro_paths, "CSIRO")
    print(f"CSIRO features shape: {csiro_features.shape}")

    # Helper function for MMD
    def compute_mmd(X, Y, gamma=None):
        """Compute MMD between two sets of features."""
        if gamma is None:
            from scipy.spatial.distance import pdist
            all_dists = pdist(np.vstack([X[:100], Y[:100]]))
            gamma = 1.0 / (2 * np.median(all_dists) ** 2)

        def rbf_kernel(X, Y, gamma):
            XX = np.sum(X ** 2, axis=1, keepdims=True)
            YY = np.sum(Y ** 2, axis=1, keepdims=True)
            distances = XX + YY.T - 2 * np.dot(X, Y.T)
            return np.exp(-gamma * distances)

        K_XX = rbf_kernel(X, X, gamma)
        K_YY = rbf_kernel(Y, Y, gamma)
        K_XY = rbf_kernel(X, Y, gamma)

        m = X.shape[0]
        n = Y.shape[0]

        mmd = (np.sum(K_XX) / (m * m) +
               np.sum(K_YY) / (n * n) -
               2 * np.sum(K_XY) / (m * n))

        return np.sqrt(max(mmd, 0))

    # Compute baseline MMD (random split of CSIRO)
    csiro_features_shuffled = csiro_features.copy()
    np.random.shuffle(csiro_features_shuffled)
    mid = len(csiro_features_shuffled) // 2
    baseline_mmd = compute_mmd(csiro_features_shuffled[:mid], csiro_features_shuffled[mid:])
    print(f"Baseline MMD (CSIRO random split): {baseline_mmd:.4f}")

    # =========================================
    # Analysis: State-based domain gaps within CSIRO
    # =========================================
    print("\n=== State-based domain gap analysis ===")
    unique_states = list(set(csiro_states))
    print(f"States: {unique_states}")

    state_features = {}
    for state in unique_states:
        state_idx = [i for i, s in enumerate(csiro_states) if s == state]
        state_features[state] = csiro_features[state_idx]
        print(f"  {state}: {len(state_idx)} images")

    # Compute pairwise MMD between states
    print("\nPairwise MMD between states:")
    state_mmd = {}
    for i, state1 in enumerate(unique_states):
        for state2 in unique_states[i+1:]:
            mmd = compute_mmd(state_features[state1], state_features[state2])
            state_mmd[f"{state1}-{state2}"] = mmd
            ratio = mmd / (baseline_mmd + 1e-8)
            print(f"  {state1} vs {state2}: MMD={mmd:.4f} ({ratio:.2f}x baseline)")

    max_state_mmd = max(state_mmd.values()) if state_mmd else 0
    print(f"\nMax state-to-state MMD: {max_state_mmd:.4f} ({max_state_mmd/(baseline_mmd+1e-8):.2f}x baseline)")

    # If GrassClover available, do full comparison
    if grassclover_available and len(grassclover_paths) > 0:
        print("\n=== Extracting GrassClover features ===")
        gc_features = extract_features(grassclover_paths, "GrassClover")
        print(f"GrassClover features shape: {gc_features.shape}")

        # =========================================
        # Analysis 1: MMD (Maximum Mean Discrepancy)
        # =========================================
        print("\n=== Computing CSIRO vs GrassClover MMD ===")
        mmd_score = compute_mmd(csiro_features, gc_features)
        print(f"MMD score: {mmd_score:.4f}")
        print(f"MMD ratio (domain/baseline): {mmd_score / (baseline_mmd + 1e-8):.2f}x")

        # =========================================
        # Analysis 2: Cross-domain kNN accuracy
        # =========================================
        print("\n=== Cross-domain kNN accuracy ===")
        all_features = np.vstack([csiro_features, gc_features])
        all_labels = np.array([0] * len(csiro_features) + [1] * len(gc_features))

        np.random.seed(42)
        indices = np.random.permutation(len(all_features))
        train_size = int(0.7 * len(indices))
        train_idx, test_idx = indices[:train_size], indices[train_size:]

        knn = KNeighborsClassifier(n_neighbors=5)
        knn.fit(all_features[train_idx], all_labels[train_idx])
        preds = knn.predict(all_features[test_idx])
        domain_acc = accuracy_score(all_labels[test_idx], preds)

        print(f"Domain classification accuracy: {domain_acc:.2%}")
        print("  (50% = domains indistinguishable, 100% = completely different)")

        # =========================================
        # Analysis 3: t-SNE visualization
        # =========================================
        print("\n=== Creating visualizations ===")
        n_vis = min(300, len(csiro_features), len(gc_features))
        vis_csiro = csiro_features[np.random.choice(len(csiro_features), n_vis, replace=False)]
        vis_gc = gc_features[np.random.choice(len(gc_features), n_vis, replace=False)]
        vis_features = np.vstack([vis_csiro, vis_gc])
        vis_labels = ['CSIRO'] * n_vis + ['GrassClover'] * n_vis

        print("  Running t-SNE...")
        tsne = TSNE(n_components=2, perplexity=30, random_state=42)
        tsne_coords = tsne.fit_transform(vis_features)

        plt.figure(figsize=(10, 8))
        colors = ['#1f77b4' if l == 'CSIRO' else '#ff7f0e' for l in vis_labels]
        plt.scatter(tsne_coords[:, 0], tsne_coords[:, 1], c=colors, alpha=0.6, s=20)
        plt.title(f't-SNE: CSIRO vs GrassClover\nMMD={mmd_score:.4f}, Domain Acc={domain_acc:.1%}')
        plt.xlabel('t-SNE 1')
        plt.ylabel('t-SNE 2')

        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='#1f77b4', label='CSIRO'),
                           Patch(facecolor='#ff7f0e', label='GrassClover')]
        plt.legend(handles=legend_elements, loc='upper right')
    else:
        # CSIRO-only mode: analyze state-based gaps
        mmd_score = max_state_mmd
        domain_acc = 0.5  # Placeholder

        print("\n=== Creating state-based visualization ===")
        n_vis = min(100, min(len(f) for f in state_features.values()))

        vis_features_list = []
        vis_labels = []
        for state in unique_states:
            sample_idx = np.random.choice(len(state_features[state]), n_vis, replace=False)
            vis_features_list.append(state_features[state][sample_idx])
            vis_labels.extend([state] * n_vis)

        vis_features = np.vstack(vis_features_list)

        print("  Running t-SNE...")
        tsne = TSNE(n_components=2, perplexity=30, random_state=42)
        tsne_coords = tsne.fit_transform(vis_features)

        plt.figure(figsize=(10, 8))
        state_colors = {'NSW': '#1f77b4', 'Victoria': '#ff7f0e', 'Tasmania': '#2ca02c', 'WA': '#d62728'}
        colors = [state_colors.get(l, '#7f7f7f') for l in vis_labels]
        plt.scatter(tsne_coords[:, 0], tsne_coords[:, 1], c=colors, alpha=0.6, s=20)
        plt.title(f't-SNE: CSIRO by State\nMax state MMD={max_state_mmd:.4f}')
        plt.xlabel('t-SNE 1')
        plt.ylabel('t-SNE 2')

        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor=c, label=s) for s, c in state_colors.items() if s in unique_states]
        plt.legend(handles=legend_elements, loc='upper right')

    tsne_path = output_dir / "domain_tsne.png"
    plt.savefig(tsne_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {tsne_path}")

    # UMAP if available
    if HAS_UMAP:
        print("  Running UMAP...")
        reducer = umap.UMAP(n_components=2, random_state=42)
        umap_coords = reducer.fit_transform(vis_features)

        plt.figure(figsize=(10, 8))
        plt.scatter(umap_coords[:, 0], umap_coords[:, 1], c=colors, alpha=0.6, s=20)
        plt.title(f'UMAP: CSIRO vs GrassClover\nMMD={mmd_score:.4f}, Domain Acc={domain_acc:.1%}')
        plt.xlabel('UMAP 1')
        plt.ylabel('UMAP 2')
        plt.legend(handles=legend_elements, loc='upper right')

        umap_path = output_dir / "domain_umap.png"
        plt.savefig(umap_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {umap_path}")

    # =========================================
    # Analysis 4: Feature statistics
    # =========================================
    print("\n=== Feature statistics ===")

    csiro_mean = np.mean(csiro_features, axis=0)
    csiro_std = np.std(csiro_features, axis=0)

    if grassclover_available and len(grassclover_paths) > 0:
        gc_mean = np.mean(gc_features, axis=0)
        gc_std = np.std(gc_features, axis=0)

        # Cosine similarity between domain means
        mean_cosine = np.dot(csiro_mean, gc_mean) / (np.linalg.norm(csiro_mean) * np.linalg.norm(gc_mean))
        print(f"Mean feature cosine similarity: {mean_cosine:.4f}")

        # L2 distance between means (normalized)
        mean_l2 = np.linalg.norm(csiro_mean - gc_mean) / np.sqrt(len(csiro_mean))
        print(f"Mean feature L2 distance (normalized): {mean_l2:.4f}")
        n_gc = len(gc_features)
    else:
        mean_cosine = 1.0  # Self-similarity
        mean_l2 = 0.0
        n_gc = 0
        print("  (CSIRO-only mode - no external domain comparison)")

    # =========================================
    # Summary and recommendation
    # =========================================
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    if grassclover_available and len(grassclover_paths) > 0:
        print(f"\n📊 CSIRO vs GrassClover Metrics:")
        print(f"  • MMD score: {mmd_score:.4f} (baseline: {baseline_mmd:.4f}, ratio: {mmd_score/baseline_mmd:.2f}x)")
        print(f"  • Domain classification accuracy: {domain_acc:.1%}")
        print(f"  • Mean feature cosine similarity: {mean_cosine:.4f}")

        # Interpretation
        print(f"\n🔍 Interpretation:")
        if domain_acc > 0.85:
            print("  ⚠️  HIGH domain gap - domains are easily distinguishable")
            print("  → CPT should help adapt features to CSIRO domain")
            cpt_recommendation = "RECOMMENDED"
        elif domain_acc > 0.70:
            print("  📊 MODERATE domain gap - some overlap but clear differences")
            print("  → CPT may help, worth trying")
            cpt_recommendation = "WORTH_TRYING"
        else:
            print("  ✅ LOW domain gap - domains already overlap well")
            print("  → CPT unlikely to help much, features already transferable")
            cpt_recommendation = "PROBABLY_NOT_NEEDED"

        if mmd_score / baseline_mmd > 3:
            print(f"  ⚠️  MMD is {mmd_score/baseline_mmd:.1f}x higher than baseline - significant distribution shift")
        elif mmd_score / baseline_mmd > 1.5:
            print(f"  📊 MMD is {mmd_score/baseline_mmd:.1f}x higher than baseline - moderate distribution shift")
        else:
            print(f"  ✅ MMD is only {mmd_score/baseline_mmd:.1f}x higher than baseline - minor distribution shift")
    else:
        print(f"\n📊 State-based Domain Gap Analysis (CSIRO only):")
        print(f"  • Baseline MMD (random split): {baseline_mmd:.4f}")
        print(f"  • Max state-to-state MMD: {max_state_mmd:.4f} ({max_state_mmd/baseline_mmd:.2f}x baseline)")

        print(f"\n🔍 Interpretation:")
        if max_state_mmd / baseline_mmd > 2:
            print("  ⚠️  Significant state-based domain gap detected")
            print("  → This suggests CPT might help with cross-state generalization")
            cpt_recommendation = "WORTH_TRYING"
        else:
            print("  ✅ State-based gaps are relatively small")
            print("  → Domain adaptation may not be critical")
            cpt_recommendation = "UNCERTAIN_NEED_GRASSCLOVER"

        print(f"\n⚠️  Note: GrassClover not available. To properly assess CPT value:")
        print("  1. Create Kaggle secret on Modal: modal secret create kaggle-secret")
        print("  2. Add KAGGLE_USERNAME and KAGGLE_KEY")
        print("  3. Re-run this analysis")

    print(f"\n💡 CPT Recommendation: {cpt_recommendation}")

    vol.commit()

    return {
        "status": "success",
        "grassclover_available": grassclover_available,
        "mmd_score": float(mmd_score),
        "baseline_mmd": float(baseline_mmd),
        "mmd_ratio": float(mmd_score / (baseline_mmd + 1e-8)),
        "domain_accuracy": float(domain_acc),
        "mean_cosine_similarity": float(mean_cosine),
        "mean_l2_distance": float(mean_l2),
        "n_csiro": len(csiro_features),
        "n_grassclover": n_gc,
        "state_mmd": state_mmd,
        "recommendation": cpt_recommendation,
        "plots": {
            "tsne": str(output_dir / "domain_tsne.png"),
            "umap": str(output_dir / "domain_umap.png") if HAS_UMAP else None,
        }
    }


@app.local_entrypoint()
def main():
    import json
    result = analyze_domain_gap.remote()
    print(f"\n{'='*60}")
    print("RESULT:")
    print(json.dumps(result, indent=2))
