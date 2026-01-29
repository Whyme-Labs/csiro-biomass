# Weight Upload Workflow - Modal to Kaggle

## Problem Statement

Large model weights (1GB+ .pth files) can get corrupted during:
1. Training save on Modal volume
2. Download from Modal to local
3. Upload to Kaggle datasets

This document describes the verified workflow to ensure weight integrity.

---

## Root Cause Analysis (Jan 2026)

We discovered that V7c and V7d weights were getting corrupted:
- Same file downloaded multiple times gave **different MD5 hashes**
- V7 weights (working) gave **consistent MD5 hashes**
- Corruption happened at the Modal volume level, not Kaggle upload

**Evidence:**
```
# V7 (working) - consistent downloads
V7 fold0: f4141399d2004c5ee722914582b8fb20 (download 1)
V7 fold0: f4141399d2004c5ee722914582b8fb20 (download 2) ✓

# V7c (corrupted) - inconsistent downloads
V7c fold0: 8ee0361f9f6655fa53a932ccf785a6f8 (download 1)
V7c fold0: a50e2cb13ab46d96385a882d3ec3c809 (download 2) ✗
V7c fold0: 20fada16d4389eef4832bb74475ec3ff (download 3) ✗
```

---

## Verified Training Script

Use the `*_verified.py` training scripts which include:

### 1. Save with Verification
```python
def save_weights_verified(state_dict, save_path, vol):
    # 1. Save to temp file
    torch.save(state_dict, temp_path)

    # 2. Compute MD5
    md5_hash = compute_md5(temp_path)

    # 3. Verify by loading back
    loaded = torch.load(temp_path, map_location="cpu")
    # Check key counts and values match

    # 4. Move to final location
    shutil.move(temp_path, save_path)

    # 5. Commit volume immediately
    vol.commit()

    # 6. Verify MD5 after commit
    post_commit_md5 = compute_md5(save_path)
    assert post_commit_md5 == md5_hash

    return md5_hash
```

### 2. Manifest File
The training saves a manifest JSON with all MD5 hashes:
```json
{
  "model": "dinov2_2stream_v7c",
  "config": {...},
  "fold_results": [0.77, 0.78, ...],
  "mean_r2": 0.7741,
  "files": {
    "fold0": {"file": "dinov2_2stream_v7c_fold0.pth", "md5": "abc123...", "r2": 0.77},
    "fold1": {"file": "dinov2_2stream_v7c_fold1.pth", "md5": "def456...", "r2": 0.78},
    ...
  }
}
```

---

## Download Workflow

### Step 1: Download manifest first
```bash
modal volume get biomass-data dinov2_2stream_v7c_manifest.json /tmp/weights/
```

### Step 2: Download weights and verify
```bash
# Create verified download script
for fold in 0 1 2 3 4; do
  echo "Downloading fold$fold..."
  modal volume get biomass-data dinov2_2stream_v7c_fold${fold}.pth /tmp/weights/

  # Compute MD5
  ACTUAL_MD5=$(md5 -q /tmp/weights/dinov2_2stream_v7c_fold${fold}.pth)

  # Compare with manifest
  EXPECTED_MD5=$(jq -r ".files.fold${fold}.md5" /tmp/weights/dinov2_2stream_v7c_manifest.json)

  if [ "$ACTUAL_MD5" = "$EXPECTED_MD5" ]; then
    echo "  ✓ MD5 verified: $ACTUAL_MD5"
  else
    echo "  ✗ MD5 MISMATCH! Expected: $EXPECTED_MD5, Got: $ACTUAL_MD5"
    echo "  Re-downloading..."
    # Retry download
  fi
done
```

### Step 3: Create verification record
```bash
# Save MD5s for Kaggle upload verification
cd /tmp/weights
md5 *.pth > checksums.md5
```

---

## Upload to Kaggle Workflow

### Step 1: Create dataset metadata
```json
{
  "title": "DINOv2 2-Stream V7c Weights",
  "id": "username/dinov2-2stream-v7c-weights",
  "licenses": [{"name": "CC0-1.0"}]
}
```

### Step 2: Upload with checksum file
```bash
cd /tmp/weights
kaggle datasets create
```

### Step 3: Verify upload
After upload, download from Kaggle and verify MD5:
```bash
# Create test kernel that prints MD5s
# Or download dataset and verify locally
kaggle datasets download username/dinov2-2stream-v7c-weights -p /tmp/verify/
cd /tmp/verify
unzip *.zip
md5 *.pth  # Compare with original checksums.md5
```

---

## Quick Commands

### Train with verification
```bash
# V7c
modal run kaggle_kernel/train_dinov2_2stream_v7c_verified.py

# V7d
modal run kaggle_kernel/train_dinov2_2stream_v7d_verified.py
```

### Download with verification
```bash
# Create download script
cat > download_verified.sh << 'EOF'
#!/bin/bash
MODEL=$1
DEST=$2

mkdir -p $DEST

# Download manifest
modal volume get biomass-data ${MODEL}_manifest.json $DEST/

# Download and verify each fold
for fold in 0 1 2 3 4; do
  echo "Downloading ${MODEL}_fold${fold}.pth..."
  modal volume get biomass-data ${MODEL}_fold${fold}.pth $DEST/

  ACTUAL=$(md5 -q $DEST/${MODEL}_fold${fold}.pth)
  EXPECTED=$(python3 -c "import json; m=json.load(open('$DEST/${MODEL}_manifest.json')); print(m['files']['fold$fold']['md5'])")

  if [ "$ACTUAL" = "$EXPECTED" ]; then
    echo "  ✓ Verified: $ACTUAL"
  else
    echo "  ✗ MISMATCH! Retrying..."
    modal volume get biomass-data ${MODEL}_fold${fold}.pth $DEST/
  fi
done

# Save checksums
cd $DEST && md5 *.pth > checksums.md5
echo "Done! Checksums saved to $DEST/checksums.md5"
EOF

chmod +x download_verified.sh

# Usage
./download_verified.sh dinov2_2stream_v7c /tmp/v7c_weights
./download_verified.sh dinov2_2stream_v7d /tmp/v7d_weights
```

### Upload to Kaggle
```bash
cd /tmp/v7c_weights

# Create metadata
cat > dataset-metadata.json << EOF
{
  "title": "DINOv2 2-Stream V7c Weights",
  "id": "username/dinov2-2stream-v7c-weights",
  "licenses": [{"name": "CC0-1.0"}]
}
EOF

# Upload
kaggle datasets create

# Or create new version
kaggle datasets version -m "Verified weights with MD5 checksums"
```

---

## Troubleshooting

### Inconsistent MD5 on downloads
**Cause:** Modal volume corruption or incomplete write during training.
**Solution:** Re-train using `*_verified.py` scripts.

### Kaggle upload corrupts files
**Cause:** Large file upload interruption.
**Solutions:**
1. Use `kaggle datasets create -r zip` to upload as single archive
2. Upload one file at a time
3. Create new dataset (not version) if issues persist

### Kernel fails with "archive is corrupted"
**Cause:** Weight file corrupted at source or during upload.
**Solution:**
1. Download fresh from Modal with MD5 verification
2. Compare with manifest MD5
3. Re-upload to Kaggle

---

## Checklist Before Submission

- [ ] Training used `*_verified.py` script
- [ ] Manifest JSON was created with MD5 hashes
- [ ] Downloads verified against manifest MD5
- [ ] checksums.md5 file included in dataset
- [ ] All folds loaded successfully in test kernel
- [ ] Submission code uses correct WEIGHTS_DIR path
