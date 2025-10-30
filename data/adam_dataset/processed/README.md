# 📊 Processed Dataset Directory

This directory is for storing preprocessed and cached dataset files generated during benchmark execution.

## 🗂️ Generated Files

After running the benchmark, you may find:

```
processed/
├── patches/
│   ├── train_patches.npz     # Cached training patches
│   ├── val_patches.npz       # Cached validation patches  
│   └── test_patches.npz      # Cached test patches
├── metadata/
│   ├── dataset_info.json     # Dataset statistics
│   ├── subject_splits.json   # Train/val/test splits
│   └── aneurysm_coords.json  # Aneurysm location cache
└── preprocessed/
    ├── 10025_processed.nii.gz # Preprocessed volumes
    └── [subject_id]_processed.nii.gz
```

## ⚠️ Important Notes

- **Files auto-generated:** These files are created automatically during benchmark runs
- **Excluded from Git:** All processed files are ignored by `.gitignore` 
- **Safe to delete:** You can safely remove this directory - it will be recreated
- **Speed optimization:** Cached files speed up subsequent benchmark runs

## 🧹 Cleanup

To clear all processed files:

```bash
rm -rf data/adam_dataset/processed/*
# Keep this README
cp data/adam_dataset/processed/README.md /tmp/
mkdir -p data/adam_dataset/processed/
mv /tmp/README.md data/adam_dataset/processed/
```

Or simply rerun the benchmark - it will handle missing files gracefully.
