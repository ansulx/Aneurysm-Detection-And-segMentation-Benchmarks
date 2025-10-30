# 🧠 ADAM Dataset - Aneurysm Detection and Morphology

## 📋 Dataset Information

**Official Website:** [ADAM Challenge](https://adam.isi.uu.nl/)  
**Paper:** "Automatic aneurysm detection and morphometry from TOF-MRA"  
**Task:** Intracranial aneurysm segmentation in 3D Time-of-Flight MR Angiography  
**Modality:** TOF-MRA (Time-of-Flight Magnetic Resonance Angiography)  
**Ground Truth:** Expert-annotated aneurysm masks  

## 🗂️ Expected File Structure

Place downloaded ADAM dataset files in this directory following this structure:

```
raw/
├── 10025/
│   ├── aneurysms.nii.gz          # Binary aneurysm mask (REQUIRED)
│   ├── orig/
│   │   ├── TOF.nii.gz            # Original TOF-MRA (REQUIRED)
│   │   ├── struct.nii.gz         # Structural MRI (optional)
│   │   └── struct_aligned.nii.gz # Aligned structural (optional)
│   └── pre/
│       ├── TOF.nii.gz            # Preprocessed TOF-MRA (optional)
│       ├── struct.nii.gz         # Preprocessed structural (optional)
│       └── struct_aligned.nii.gz # Preprocessed aligned (optional)
├── 10026/ ... 10030/             # Additional subjects
└── README.md                     # This file
```

## ✅ Required Files (Minimum Setup)

For each subject (e.g., `10025`):
1. **`aneurysms.nii.gz`** - Ground truth segmentation mask
2. **`orig/TOF.nii.gz`** - Time-of-Flight MRA input image

*Note: The benchmark uses TOF-only input by default due to dimension compatibility.*

## 📊 Dataset Statistics

- **Subjects:** 6+ (10025, 10026, 10027, 10028, 10029, 10030)
- **Image Size:** Variable (typically ~448×448×128 voxels)
- **Voxel Spacing:** ~0.4×0.4×0.8 mm³
- **Data Type:** 16-bit integers (NIfTI format)
- **Challenge:** Extremely sparse annotations (~0.01% aneurysm voxels)

## 🎯 Benchmark Usage

The unified benchmark expects this exact structure:

```bash
# Quick validation
python unified_benchmark.py --data_path data/adam_dataset/raw --quick_test

# Full benchmark (15 models)
python unified_benchmark.py --data_path data/adam_dataset/raw --all_models

# Custom model selection
python unified_benchmark.py --data_path data/adam_dataset/raw --models unet3d unetr mamba_unet
```

## 🔧 Preprocessing Applied

The benchmark applies these preprocessing steps automatically:

1. **Loading:** NIfTI files loaded with nibabel
2. **Normalization:** Z-score normalization on foreground voxels
3. **Clipping:** Outliers clipped to [-3, 3] range  
4. **Patching:** 64×64×64 patches extracted with aneurysm-focused sampling
5. **Augmentation:** Random rotations, scaling (optional)

## ⚠️ Common Issues

**Dimension Mismatch:**
- TOF and structural images may have different dimensions
- Benchmark uses TOF-only input by default to avoid this

**Empty Slices:**
- Some patches may contain no aneurysm voxels (expected)
- Aneurysm-focused sampling ensures balanced positive/negative patches

**Memory Issues:**
- Large 3D volumes require significant GPU memory
- Use `--quick_test` for initial validation with smaller patches

## 📈 Expected Performance

Based on our benchmark results:

| Model | Dice Score | Notes |
|-------|------------|-------|
| UNet3D | **0.3863** | Best performer |
| Mamba-UNet | 0.2461 | Next-gen promise |
| UNETR | 0.1117 | Transformer hybrid |
| U-Net (2D) | 0.0105 | Poor for 3D data |

## 📜 Citation

If you use this dataset, please cite:

```bibtex
@article{adam_challenge,
  title={Automatic aneurysm detection and morphometry from TOF-MRA},
  journal={Medical Image Analysis},
  year={2020},
  publisher={Elsevier}
}
```

## 🆘 Need Help?

- **Dataset download issues:** Check [ADAM Challenge website](https://adam.isi.uu.nl/)
- **Setup problems:** See main `README.md` and `UNIFIED_USAGE.md`
- **Benchmark errors:** Check logs in `benchmark_results/` directory
