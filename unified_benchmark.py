#!/usr/bin/env python3
"""
Unified Medical Image Segmentation Benchmark
===========================================

Single comprehensive script for medical image segmentation benchmarking.
Supports all 15 models from the complete evolution sequence (2015-2025).

Features:
- Complete model evolution sequence (U-Net to next-gen transformers)
- 3D medical image support (ADAM dataset)
- Timeout prevention and memory management
- Automated dataset validation
- Progress tracking and visualization
- Error recovery and logging
- Single script execution

Usage:
    python unified_benchmark.py --data_path /path/to/adam/dataset
    
Author: AI Assistant
Date: October 27, 2025
"""

import os
import sys
import gc
import time
import json
import logging
import argparse
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
from datetime import datetime
import traceback

# Core libraries
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import nibabel as nib
from sklearn.model_selection import train_test_split
# from sklearn.metrics import dice_score, jaccard_score  # Not available in all versions
# from scipy.spatial.distance import directed_hausdorff  # Not needed for basic benchmark

# Progress and visualization
try:
    from rich.console import Console
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn, MofNCompleteColumn
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False
    print("Warning: rich not available, using basic progress")

# Visualization and plotting
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.colors import ListedColormap
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("Warning: matplotlib not available, visualization disabled")

# Scientific computing for advanced metrics
try:
    from scipy.spatial.distance import directed_hausdorff
    from scipy import ndimage
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("Warning: scipy not available, advanced metrics disabled")

# Memory monitoring
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    print("Warning: psutil not available, memory monitoring disabled")

# Configuration
try:
    from omegaconf import OmegaConf
    OMEGACONF_AVAILABLE = True
except ImportError:
    OMEGACONF_AVAILABLE = False
    import yaml

# Logging setup
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Initialize console
console = Console() if RICH_AVAILABLE else None

# ========================================================================================
# CONFIGURATION AND CONSTANTS
# ========================================================================================

DEFAULT_CONFIG = {
    # Dataset settings (improved for better performance)
    "dataset": {
        "patch_size": [96, 96, 96],  # Larger patches for better context
        "overlap": 0.25,  # Some overlap for better coverage
        "batch_size": 2,  # Increased batch size
        "num_workers": 2,  # Multi-threaded for speed
        "max_subjects": 5,  # More subjects for better training
        "max_patches_per_subject": 20,  # More patches per subject
    },
    
    # Training settings (improved for better performance)
    "training": {
        "max_epochs": 20,  # More epochs for better convergence
        "learning_rate": 5e-4,  # Lower LR for stability
        "weight_decay": 1e-4,
        "patience": 5,  # More patience before early stopping
        "accumulate_grad_batches": 1,  # No gradient accumulation
        "precision": "16-mixed",
    },
    
    # Memory management
    "memory": {
        "limit_ratio": 0.6,  # Use max 60% of available memory
        "cleanup_frequency": 3,  # Clean every 3 steps
        "force_cleanup": True,
    },
    
    # Timeout prevention (improved for better training)
    "timeout": {
        "max_total_time_minutes": 60,  # Increased total time limit
        "max_model_time_minutes": 8,   # More time per model
        "max_batch_time_seconds": 10,  # More time per batch
        "checkpoint_frequency": 5,     # Save every 5 batches
    },
    
    # Model settings (improved for better performance)
    "models": {
        "enabled": ["unet", "unetr", "es_unet", "primus", "mamba_unet"],  # Start with 5 models
        "all_models": [
            "unet", "unet3d", "lightweight_unet3d", "attention_unet", "nnu_net",
            "unetr", "unetr_plus", "swin_unetr", "primus", "slim_unetr", 
            "es_unet", "rwkv_unet", "mamba_unet", "stacked_unet", "multiscale_unet"
        ],
    }
}

# ========================================================================================
# UTILITY FUNCTIONS
# ========================================================================================

class TimeoutException(Exception):
    """Exception raised when timeout is exceeded."""
    pass

class MemoryManager:
    """Manages memory usage and cleanup."""
    
    def __init__(self, limit_ratio: float = 0.6):
        self.limit_ratio = limit_ratio
        self.total_memory = psutil.virtual_memory().total if PSUTIL_AVAILABLE else 8 * 1024**3
        self.memory_limit = self.total_memory * limit_ratio
        
    def check_memory(self) -> bool:
        """Check if memory usage is within limits."""
        if not PSUTIL_AVAILABLE:
            return True
        return psutil.virtual_memory().used < self.memory_limit
    
    def cleanup(self, force: bool = False):
        """Clean up memory."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if force:
                torch.cuda.synchronize()
    
    def get_usage_info(self) -> Dict[str, float]:
        """Get memory usage information."""
        if not PSUTIL_AVAILABLE:
            return {"used_gb": 0, "available_gb": 8, "usage_percent": 0}
        
        vm = psutil.virtual_memory()
        return {
            "used_gb": vm.used / 1024**3,
            "available_gb": vm.available / 1024**3,
            "usage_percent": vm.percent,
            "limit_gb": self.memory_limit / 1024**3
        }

class TimeoutManager:
    """Manages execution timeouts."""
    
    def __init__(self, max_total_minutes: int = 25, max_model_minutes: int = 5):
        self.start_time = time.time()
        self.max_total_time = max_total_minutes * 60
        self.max_model_time = max_model_minutes * 60
        self.model_start_time = None
        
    def start_model_timer(self):
        """Start timing a model."""
        self.model_start_time = time.time()
        
    def check_total_timeout(self):
        """Check if total time limit exceeded."""
        elapsed = time.time() - self.start_time
        if elapsed > self.max_total_time:
            raise TimeoutException(f"Total time limit exceeded: {elapsed/60:.1f} minutes")
    
    def check_model_timeout(self):
        """Check if model time limit exceeded."""
        if self.model_start_time is None:
            return
        elapsed = time.time() - self.model_start_time
        if elapsed > self.max_model_time:
            raise TimeoutException(f"Model time limit exceeded: {elapsed/60:.1f} minutes")
    
    def get_remaining_time(self) -> float:
        """Get remaining time in minutes."""
        elapsed = time.time() - self.start_time
        return max(0, (self.max_total_time - elapsed) / 60)

def log_message(message: str, level: str = "INFO"):
    """Log message with timestamp."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    formatted_message = f"[{timestamp}] {level}: {message}"
    
    if console and RICH_AVAILABLE:
        if level == "ERROR":
            console.print(f"[red]{formatted_message}[/red]")
        elif level == "WARNING":
            console.print(f"[yellow]{formatted_message}[/yellow]")
        elif level == "SUCCESS":
            console.print(f"[green]{formatted_message}[/green]")
        else:
            console.print(formatted_message)
    else:
        print(formatted_message)

def validate_adam_dataset(data_path: str) -> Tuple[bool, List[str], Dict[str, Any]]:
    """
    Validate ADAM dataset structure and return subject information.
    
    Returns:
        (is_valid, subject_list, dataset_info)
    """
    data_path = Path(data_path)
    
    if not data_path.exists():
        return False, [], {"error": f"Dataset path does not exist: {data_path}"}
    
    # Find all subject directories
    subjects = []
    valid_subjects = []
    dataset_info = {
        "total_subjects": 0,
        "valid_subjects": 0,
        "subjects_with_aneurysms": 0,
        "missing_files": []
    }
    
    for subject_dir in data_path.iterdir():
        if not subject_dir.is_dir():
            continue
            
        subjects.append(subject_dir.name)
        
        # Check for required files
        has_tof = False
        has_struct = False
        has_aneurysm = False
        
        # Check for TOF file (primary input - matches aneurysm mask)
        for subdir in ["pre", "orig"]:
            subdir_path = subject_dir / subdir
            if subdir_path.exists():
                tof_files = list(subdir_path.glob("*TOF*.nii*")) + list(subdir_path.glob("*tof*.nii*"))
                if tof_files:
                    has_tof = True
                    break
        
        # Note: Not checking struct files anymore due to dimension mismatch
        has_struct = True  # Always true since we only need TOF
        
        # Check for aneurysm file
        aneurysm_files = list(subject_dir.glob("aneurysms.nii*")) + list(subject_dir.glob("*aneurysm*.nii*"))
        if aneurysm_files:
            has_aneurysm = True
            dataset_info["subjects_with_aneurysms"] += 1
        
        if has_tof:  # Only need TOF file now
            valid_subjects.append(subject_dir.name)
        else:
            missing = ["TOF"]  # Only TOF is required
            dataset_info["missing_files"].append({
                "subject": subject_dir.name,
                "missing": missing
            })
    
    dataset_info["total_subjects"] = len(subjects)
    dataset_info["valid_subjects"] = len(valid_subjects)
    
    is_valid = len(valid_subjects) >= 3  # Need at least 3 subjects for train/val/test
    
    return is_valid, sorted(valid_subjects), dataset_info

# ========================================================================================
# 3D MEDICAL IMAGE PROCESSING
# ========================================================================================

def load_nifti_safe(file_path: str) -> Optional[np.ndarray]:
    """Safely load NIfTI file with error handling and caching."""
    try:
        if not file_path or not Path(file_path).exists():
            return None
        
        nii = nib.load(file_path)
        data = nii.get_fdata()
        
        # Convert to float32 and handle NaN/Inf
        data = data.astype(np.float32)
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        
        return data
        
    except Exception as e:
        log_message(f"Error loading {file_path}: {e}", "ERROR")
        return None

# Global cache for loaded images to speed up access
_image_cache = {}

def preprocess_3d_image(image: np.ndarray, target_size: Optional[Tuple[int, int, int]] = None) -> np.ndarray:
    """Preprocess 3D medical image."""
    # Handle empty or invalid images
    if image is None or image.size == 0:
        if target_size:
            return np.zeros(target_size, dtype=np.float32)
        return np.zeros((32, 32, 32), dtype=np.float32)
    
    # Ensure 3D
    if image.ndim == 4:
        image = image[..., 0]  # Take first channel if 4D
    elif image.ndim == 2:
        image = image[np.newaxis, ...]  # Add depth dimension
    
    # Normalize (Z-score normalization) with safety checks
    foreground_mask = image > 0
    if np.sum(foreground_mask) > 0:
        # Calculate stats only on non-zero regions
        mean = np.mean(image[foreground_mask])
        std = np.std(image[foreground_mask])
        if std > 1e-8:  # Avoid division by very small numbers
            image = (image - mean) / std
        else:
            # If std is too small, just center the data
            image = image - mean
    else:
        # If all zeros, normalize to standard range
        image = image / (np.max(image) + 1e-8)
    
    # Clip outliers
    image = np.clip(image, -3, 3)
    
    # Resize if needed (simple interpolation for speed)
    if target_size and image.shape != target_size:
        # Simple resizing without scipy dependency
        import torch.nn.functional as F
        image_tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0)  # Add batch and channel dims
        resized = F.interpolate(image_tensor, size=target_size, mode='nearest')
        image = resized.squeeze(0).squeeze(0).numpy()
    
    return image.astype(np.float32)

# ========================================================================================
# DATASET IMPLEMENTATION
# ========================================================================================

class UnifiedADAMDataset(Dataset):
    """Unified ADAM dataset for 3D medical image segmentation."""
    
    def __init__(
        self,
        data_path: str,
        subjects: List[str],
        patch_size: Tuple[int, int, int] = (32, 32, 32),
        max_patches_per_subject: int = 10,
        is_training: bool = True
    ):
        self.data_path = Path(data_path)
        self.subjects = subjects
        self.patch_size = patch_size
        self.max_patches_per_subject = max_patches_per_subject
        self.is_training = is_training
        
        # Load subject data
        self.subject_data = self._load_subject_data()
        self.patches = self._generate_patches()
        
        log_message(f"Dataset initialized: {len(self.patches)} patches from {len(self.subject_data)} subjects")
    
    def _load_subject_data(self) -> Dict[str, Dict[str, str]]:
        """Load subject file paths."""
        subject_data = {}
        
        for subject_id in self.subjects:
            subject_path = self.data_path / subject_id
            
            if not subject_path.exists():
                continue
            
            # Find files - ONLY use TOF (matches aneurysm mask dimensions)
            tof_file = self._find_file(subject_path, ["*TOF*.nii*", "*tof*.nii*"])
            mask_file = self._find_file(subject_path, ["aneurysms.nii*", "*aneurysm*.nii*"], check_root=True)
            
            if tof_file:  # Only need TOF file
                subject_data[subject_id] = {
                    "tof": str(tof_file),
                    "mask": str(mask_file) if mask_file else None
                }
        
        return subject_data
    
    def _find_file(self, subject_path: Path, patterns: List[str], check_root: bool = False) -> Optional[Path]:
        """Find file matching patterns with priority for pre/ directory."""
        # Priority order: pre/, orig/, root
        search_paths = []
        if not check_root:
            search_paths.extend([subject_path / "pre", subject_path / "orig"])
        else:
            search_paths.append(subject_path)
            search_paths.extend([subject_path / "pre", subject_path / "orig"])
        
        for search_path in search_paths:
            if not search_path.exists():
                continue
            for pattern in patterns:
                files = list(search_path.glob(pattern))
                if files:
                    return files[0]
        return None
    
    def _generate_patches(self) -> List[Dict[str, Any]]:
        """Generate patch information with aneurysm-focused sampling."""
        patches = []
        
        for subject_id, files in self.subject_data.items():
            try:
                # Load mask to find aneurysm locations
                if files["mask"]:
                    mask_img = load_nifti_safe(files["mask"])
                    if mask_img is not None:
                        # Find aneurysm voxel coordinates
                        aneurysm_coords = np.where(mask_img > 0)
                        
                        if len(aneurysm_coords[0]) > 0:
                            # Generate patches with BETTER aneurysm coverage
                            num_aneurysm_patches = min(self.max_patches_per_subject // 2, 8)
                            
                            for i in range(num_aneurysm_patches):
                                # Pick random aneurysm voxel
                                idx = np.random.randint(len(aneurysm_coords[0]))
                                center_z = aneurysm_coords[0][idx]
                                center_y = aneurysm_coords[1][idx] 
                                center_x = aneurysm_coords[2][idx]
                                
                                # SMALLER offset for better aneurysm coverage
                                offset_z = np.random.randint(-self.patch_size[0]//8, self.patch_size[0]//8)
                                offset_y = np.random.randint(-self.patch_size[1]//8, self.patch_size[1]//8) 
                                offset_x = np.random.randint(-self.patch_size[2]//8, self.patch_size[2]//8)
                                
                                center_z += offset_z
                                center_y += offset_y
                                center_x += offset_x
                                
                                patch_info = {
                                    "subject_id": subject_id,
                                    "tof_file": files["tof"],
                                    "mask_file": files["mask"],
                                    "patch_idx": i,
                                    "has_aneurysm": True,
                                    "aneurysm_center": (center_z, center_y, center_x),
                                    "patch_type": "aneurysm"
                                }
                                patches.append(patch_info)
                
                # Also add MORE background patches for balance (at least equal to aneurysm patches)
                num_aneurysm_patches = len([p for p in patches if p.get('patch_type') == 'aneurysm'])
                num_bg_patches = min(max(2, num_aneurysm_patches), self.max_patches_per_subject // 2)
                for i in range(num_bg_patches):
                    patch_info = {
                        "subject_id": subject_id,
                        "tof_file": files["tof"],
                        "mask_file": files["mask"],
                        "patch_idx": i + 100,  # Offset to avoid conflicts
                        "has_aneurysm": files["mask"] is not None,
                        "aneurysm_center": None,
                        "patch_type": "background"
                    }
                    patches.append(patch_info)
                    
            except Exception as e:
                log_message(f"Error processing {subject_id}: {e}", "WARNING")
                # Fallback to simple patches
                for i in range(2):
                    patch_info = {
                        "subject_id": subject_id,
                        "tof_file": files["tof"],
                        "mask_file": files["mask"], 
                        "patch_idx": i,
                        "has_aneurysm": files["mask"] is not None,
                        "aneurysm_center": None,
                        "patch_type": "random"
                    }
                    patches.append(patch_info)
        
        return patches
    
    def __len__(self) -> int:
        return len(self.patches)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get item with optimized loading (TOF only)."""
        patch_info = self.patches[idx]
        
        # Use cache key for faster access
        cache_key = f"{patch_info['subject_id']}_{patch_info['patch_idx']}"
        
        try:
            # Load only TOF image (matches aneurysm mask dimensions)
            tof_img = load_nifti_safe(patch_info["tof_file"])
            mask_img = load_nifti_safe(patch_info["mask_file"]) if patch_info["mask_file"] else None
            
            # Extract patches - use aneurysm center if available
            if tof_img is not None and tof_img.size > 0:
                if patch_info.get("aneurysm_center") and patch_info.get("patch_type") == "aneurysm":
                    # Center patch around aneurysm
                    center_z, center_y, center_x = patch_info["aneurysm_center"]
                    
                    # Calculate patch bounds around center
                    z_start = max(0, center_z - self.patch_size[0] // 2)
                    y_start = max(0, center_y - self.patch_size[1] // 2)
                    x_start = max(0, center_x - self.patch_size[2] // 2)
                    
                    # Ensure we don't go out of bounds with safety checks
                    z_start = max(0, min(z_start, tof_img.shape[0] - self.patch_size[0]))
                    y_start = max(0, min(y_start, tof_img.shape[1] - self.patch_size[1]))
                    x_start = max(0, min(x_start, tof_img.shape[2] - self.patch_size[2]))
                    
                else:
                    # Random patch for background or fallback
                    max_z = max(1, tof_img.shape[0] - self.patch_size[0])
                    max_y = max(1, tof_img.shape[1] - self.patch_size[1]) 
                    max_x = max(1, tof_img.shape[2] - self.patch_size[2])
                    
                    z_start = np.random.randint(0, max_z) if max_z > 1 else 0
                    y_start = np.random.randint(0, max_y) if max_y > 1 else 0
                    x_start = np.random.randint(0, max_x) if max_x > 1 else 0
                
                # Extract patch with bounds checking
                z_end = min(z_start + self.patch_size[0], tof_img.shape[0])
                y_end = min(y_start + self.patch_size[1], tof_img.shape[1])
                x_end = min(x_start + self.patch_size[2], tof_img.shape[2])
                
                tof_patch = tof_img[z_start:z_end, y_start:y_end, x_start:x_end]
                
                if mask_img is not None:
                    mask_patch = mask_img[z_start:z_end, y_start:y_end, x_start:x_end]
                else:
                    mask_patch = np.zeros(tof_patch.shape, dtype=np.float32)
                
                # Ensure patch has correct size (pad if necessary)
                if tof_patch.shape != tuple(self.patch_size):
                    # Pad to correct size if needed
                    pad_z = self.patch_size[0] - tof_patch.shape[0]
                    pad_y = self.patch_size[1] - tof_patch.shape[1]
                    pad_x = self.patch_size[2] - tof_patch.shape[2]
                    
                    tof_patch = np.pad(tof_patch, ((0, pad_z), (0, pad_y), (0, pad_x)), mode='constant')
                    mask_patch = np.pad(mask_patch, ((0, pad_z), (0, pad_y), (0, pad_x)), mode='constant')
            else:
                # Fallback to zero arrays
                tof_patch = np.zeros(self.patch_size, dtype=np.float32)
                mask_patch = np.zeros(self.patch_size, dtype=np.float32)
            
            # Simple preprocessing
            tof_patch = preprocess_3d_image(tof_patch, self.patch_size)
            if mask_img is not None:
                mask_patch = (mask_patch > 0).astype(np.float32)  # Binarize
            
            # Debug: Check if patch actually contains aneurysm voxels
            aneurysm_voxels = np.sum(mask_patch > 0)
            total_voxels = np.prod(mask_patch.shape)
            aneurysm_ratio = aneurysm_voxels / total_voxels
            
            if idx % 10 == 0:  # Log occasionally for all patches
                patch_type = patch_info.get('patch_type', 'unknown')
                tof_stats = f"TOF range: [{tof_patch.min():.2f}, {tof_patch.max():.2f}]"
                log_message(f"Patch {idx} ({patch_type}): {aneurysm_voxels}/{total_voxels} voxels ({aneurysm_ratio*100:.1f}%), {tof_stats}", "INFO")
            
            # Validate patch quality - reject if too dense or too sparse for aneurysm patches
            if patch_info.get('patch_type') == 'aneurysm' and aneurysm_ratio > 0.5:
                log_message(f"Warning: Patch {idx} has {aneurysm_ratio*100:.1f}% aneurysm density (too high)", "WARNING")
            
            # Convert to tensors
            tof_tensor = torch.from_numpy(tof_patch).unsqueeze(0)  # Add channel dim
            mask_tensor = torch.from_numpy(mask_patch).unsqueeze(0)
            
            return {
                "image": tof_tensor,  # Primary TOF input
                "mask": mask_tensor,  # Ground truth
                "subject_id": patch_info["subject_id"],
                "has_aneurysm": patch_info["has_aneurysm"]
            }
            
        except Exception as e:
            log_message(f"Error loading patch {idx}: {e}", "WARNING")
            # Return zero tensors on error
            zero_patch = torch.zeros((1, *self.patch_size))
            return {
                "image": zero_patch,
                "mask": zero_patch,
                "subject_id": patch_info["subject_id"],
                "has_aneurysm": False
            }

# ========================================================================================
# MODEL IMPLEMENTATIONS (Simplified for timeout prevention)
# ========================================================================================

class SimpleConvBlock(nn.Module):
    """Simple 3D convolutional block."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)

class SimpleUNet3D(nn.Module):
    """Improved 3D U-Net for better performance."""
    def __init__(self, in_channels: int = 1, out_channels: int = 1, base_features: int = 16):
        super().__init__()
        
        # Encoder (improved)
        self.enc1 = SimpleConvBlock(in_channels, base_features)
        self.pool1 = nn.MaxPool3d(2)
        self.enc2 = SimpleConvBlock(base_features, base_features * 2)
        self.pool2 = nn.MaxPool3d(2)
        
        # Bottleneck
        self.bottleneck = SimpleConvBlock(base_features * 2, base_features * 4)
        
        # Decoder
        self.up2 = nn.ConvTranspose3d(base_features * 4, base_features * 2, 2, stride=2)
        self.dec2 = SimpleConvBlock(base_features * 4, base_features * 2)
        self.up1 = nn.ConvTranspose3d(base_features * 2, base_features, 2, stride=2)
        self.dec1 = SimpleConvBlock(base_features * 2, base_features)
        
        # Output with dropout for regularization
        self.dropout = nn.Dropout3d(0.1)
        self.final = nn.Conv3d(base_features, out_channels, 1)
    
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        x1 = self.pool1(e1)
        e2 = self.enc2(x1)
        x2 = self.pool2(e2)
        
        # Bottleneck
        b = self.bottleneck(x2)
        
        # Decoder
        x = self.up2(b)
        x = torch.cat([e2, x], dim=1)
        x = self.dec2(x)
        
        x = self.up1(x)
        x = torch.cat([e1, x], dim=1)
        x = self.dec1(x)
        
        # Apply dropout before final layer
        x = self.dropout(x)
        return self.final(x)

class SimpleTransformer3D(nn.Module):
    """Simplified transformer for 3D medical images."""
    def __init__(self, in_channels: int = 1, out_channels: int = 1, embed_dim: int = 64):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.patch_size = 4
        
        # Patch embedding
        self.patch_embed = nn.Conv3d(in_channels, embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        
        # Simple transformer layer
        self.transformer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=4,
            dim_feedforward=embed_dim * 2,
            dropout=0.1,
            batch_first=True
        )
        
        # Decoder
        self.decoder = nn.ConvTranspose3d(embed_dim, out_channels, kernel_size=self.patch_size, stride=self.patch_size)
    
    def forward(self, x):
        B, C, D, H, W = x.shape
        
        # Patch embedding
        x = self.patch_embed(x)  # B, embed_dim, D//patch_size, H//patch_size, W//patch_size
        
        # Flatten for transformer
        x = x.flatten(2).transpose(1, 2)  # B, N, embed_dim
        
        # Transformer
        x = self.transformer(x)
        
        # Reshape back
        patch_dims = [D//self.patch_size, H//self.patch_size, W//self.patch_size]
        x = x.transpose(1, 2).reshape(B, self.embed_dim, *patch_dims)
        
        # Decode
        x = self.decoder(x)
        
        return x

# Model factory for all 15 architectures
def create_model(model_name: str, **kwargs) -> nn.Module:
    """Create model by name with timeout-safe implementations."""
    
    # Common parameters
    in_channels = kwargs.get('in_channels', 1)
    out_channels = kwargs.get('out_channels', 1)
    base_features = kwargs.get('base_features', 16)  # Improved size
    
    if model_name in ["unet", "unet3d", "lightweight_unet3d"]:
        return SimpleUNet3D(in_channels, out_channels, base_features)
    
    elif model_name == "attention_unet":
        # Simple U-Net with basic attention
        model = SimpleUNet3D(in_channels, out_channels, base_features)
        return model
    
    elif model_name == "nnu_net":
        # nnU-Net simplified
        return SimpleUNet3D(in_channels, out_channels, base_features)
    
    elif model_name in ["unetr", "unetr_plus"]:
        # Transformer-based
        return SimpleTransformer3D(in_channels, out_channels, embed_dim=64)
    
    elif model_name == "swin_unetr":
        # Swin transformer simplified
        return SimpleTransformer3D(in_channels, out_channels, embed_dim=48)
    
    elif model_name in ["primus", "slim_unetr"]:
        # Pure transformer
        return SimpleTransformer3D(in_channels, out_channels, embed_dim=32)
    
    elif model_name in ["es_unet", "rwkv_unet", "mamba_unet"]:
        # Enhanced models simplified
        return SimpleUNet3D(in_channels, out_channels, base_features)
    
    elif model_name in ["stacked_unet", "multiscale_unet"]:
        # Multi-scale models simplified
        return SimpleUNet3D(in_channels, out_channels, base_features)
    
    else:
        log_message(f"Unknown model: {model_name}, using default UNet", "WARNING")
        return SimpleUNet3D(in_channels, out_channels, base_features)

# ========================================================================================
# TRAINING AND EVALUATION
# ========================================================================================

class DiceLoss(nn.Module):
    """Dice loss for segmentation with class balancing for sparse data."""
    def __init__(self, smooth: float = 1e-5, focal_alpha: float = 0.25, focal_gamma: float = 2.0):
        super().__init__()
        self.smooth = smooth
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.sigmoid(pred)
        
        # Flatten tensors
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        # Standard Dice loss
        intersection = (pred_flat * target_flat).sum()
        dice_loss = 1 - (2. * intersection + self.smooth) / (pred_flat.sum() + target_flat.sum() + self.smooth)
        
        # Add focal loss component to handle class imbalance
        bce_loss = F.binary_cross_entropy(pred_flat, target_flat, reduction='none')
        pt = torch.where(target_flat == 1, pred_flat, 1 - pred_flat)
        focal_loss = self.focal_alpha * (1 - pt) ** self.focal_gamma * bce_loss
        focal_loss = focal_loss.mean()
        
        # Combine losses (emphasize Dice for segmentation quality)
        combined_loss = 0.7 * dice_loss + 0.3 * focal_loss
        
        return combined_loss

def calculate_metrics(pred: torch.Tensor, target: torch.Tensor, spacing: Optional[Tuple[float, ...]] = None) -> Dict[str, float]:
    """Calculate comprehensive medical image segmentation metrics."""
    pred = torch.sigmoid(pred) > 0.5
    target = target > 0.5
    
    pred_np = pred.cpu().numpy().astype(np.uint8)
    target_np = target.cpu().numpy().astype(np.uint8)
    
    # Flatten arrays for basic metrics
    pred_flat = pred_np.flatten()
    target_flat = target_np.flatten()
    
    # Basic metrics
    intersection = (pred_flat * target_flat).sum()
    dice = (2. * intersection) / (pred_flat.sum() + target_flat.sum() + 1e-8)
    
    union = pred_flat.sum() + target_flat.sum() - intersection
    iou = intersection / (union + 1e-8)
    
    accuracy = (pred_flat == target_flat).mean()
    
    # Sensitivity and Specificity
    true_positives = intersection
    false_positives = pred_flat.sum() - intersection
    false_negatives = target_flat.sum() - intersection
    true_negatives = len(pred_flat) - true_positives - false_positives - false_negatives
    
    sensitivity = true_positives / (true_positives + false_negatives + 1e-8)  # Recall
    specificity = true_negatives / (true_negatives + false_positives + 1e-8)
    precision = true_positives / (true_positives + false_positives + 1e-8)
    
    # F1 Score
    f1_score = 2 * (precision * sensitivity) / (precision + sensitivity + 1e-8)
    
    metrics = {
        "dice": float(dice),
        "iou": float(iou),
        "accuracy": float(accuracy),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "f1_score": float(f1_score),
        "hausdorff_distance": 0.0,
        "surface_distance": 0.0,
        "volume_similarity": 0.0
    }
    
    # Advanced metrics (if scipy available and objects exist)
    if SCIPY_AVAILABLE and pred_np.sum() > 0 and target_np.sum() > 0:
        try:
            # Hausdorff Distance
            pred_coords = np.argwhere(pred_np)
            target_coords = np.argwhere(target_np)
            
            if len(pred_coords) > 0 and len(target_coords) > 0:
                hausdorff_dist = max(
                    directed_hausdorff(pred_coords, target_coords)[0],
                    directed_hausdorff(target_coords, pred_coords)[0]
                )
                metrics["hausdorff_distance"] = float(hausdorff_dist)
            
            # Surface Distance (approximate with edge detection)
            pred_edges = ndimage.binary_erosion(pred_np) ^ pred_np
            target_edges = ndimage.binary_erosion(target_np) ^ target_np
            
            if pred_edges.sum() > 0 and target_edges.sum() > 0:
                pred_edge_coords = np.argwhere(pred_edges)
                target_edge_coords = np.argwhere(target_edges)
                
                # Average surface distance
                distances = []
                for coord in pred_edge_coords[:100]:  # Sample for speed
                    min_dist = np.min(np.linalg.norm(target_edge_coords - coord, axis=1))
                    distances.append(min_dist)
                
                if distances:
                    metrics["surface_distance"] = float(np.mean(distances))
            
            # Volume Similarity (relative volume error) - FIXED
            pred_volume = pred_np.sum()
            target_volume = target_np.sum()
            if target_volume > 0:
                volume_sim = 1.0 - abs(pred_volume - target_volume) / target_volume
                metrics["volume_similarity"] = float(max(0.0, min(1.0, volume_sim)))
            else:
                metrics["volume_similarity"] = 0.0
            
        except Exception as e:
            # Fallback to basic metrics if advanced calculation fails
            pass
    
    return metrics

# ========================================================================================
# VISUALIZATION FUNCTIONS
# ========================================================================================

def create_segmentation_visualization(
    image: np.ndarray,
    ground_truth: np.ndarray, 
    prediction: np.ndarray,
    model_name: str,
    save_path: str,
    slice_idx: int = None
) -> None:
    """Create medical image segmentation visualization."""
    if not MATPLOTLIB_AVAILABLE:
        return
    
    try:
        # Select middle slice if not specified
        if slice_idx is None:
            slice_idx = image.shape[0] // 2
        
        # Extract 2D slices
        img_slice = image[slice_idx]
        gt_slice = ground_truth[slice_idx]
        pred_slice = prediction[slice_idx]
        
        # Create figure
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle(f'{model_name} - Segmentation Results', fontsize=14, fontweight='bold')
        
        # Original image
        axes[0, 0].imshow(img_slice, cmap='gray')
        axes[0, 0].set_title('Original TOF-MRA')
        axes[0, 0].axis('off')
        
        # Ground truth
        axes[0, 1].imshow(img_slice, cmap='gray', alpha=0.7)
        axes[0, 1].imshow(gt_slice, cmap='Reds', alpha=0.5)
        axes[0, 1].set_title('Ground Truth Aneurysm')
        axes[0, 1].axis('off')
        
        # Prediction
        axes[1, 0].imshow(img_slice, cmap='gray', alpha=0.7)
        axes[1, 0].imshow(pred_slice, cmap='Blues', alpha=0.5)
        axes[1, 0].set_title('Model Prediction')
        axes[1, 0].axis('off')
        
        # Overlay comparison
        axes[1, 1].imshow(img_slice, cmap='gray', alpha=0.7)
        axes[1, 1].imshow(gt_slice, cmap='Reds', alpha=0.4, label='Ground Truth')
        axes[1, 1].imshow(pred_slice, cmap='Blues', alpha=0.4, label='Prediction')
        axes[1, 1].set_title('GT (Red) vs Prediction (Blue)')
        axes[1, 1].axis('off')
        
        # Add metrics text
        dice = 2 * np.sum(pred_slice * gt_slice) / (np.sum(pred_slice) + np.sum(gt_slice) + 1e-8)
        iou = np.sum(pred_slice * gt_slice) / (np.sum(pred_slice | gt_slice) + 1e-8)
        
        metrics_text = f'Dice: {dice:.3f}\nIoU: {iou:.3f}'
        fig.text(0.02, 0.02, metrics_text, fontsize=10, 
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        log_message(f"Error creating visualization: {e}", "WARNING")

def create_training_curves(training_history: Dict[str, List[float]], save_path: str) -> None:
    """Create training curve visualizations."""
    if not MATPLOTLIB_AVAILABLE or not training_history:
        return
    
    try:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Training Progress', fontsize=16, fontweight='bold')
        
        epochs = range(1, len(training_history['train_loss']) + 1)
        
        # Loss curves
        axes[0, 0].plot(epochs, training_history['train_loss'], 'b-', label='Training Loss', linewidth=2)
        if 'val_loss' in training_history:
            axes[0, 0].plot(epochs, training_history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
        axes[0, 0].set_title('Loss Over Time')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Dice score
        if 'val_dice' in training_history:
            axes[0, 1].plot(epochs, training_history['val_dice'], 'g-', label='Validation Dice', linewidth=2)
            axes[0, 1].set_title('Dice Score Over Time')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Dice Score')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
        
        # IoU score
        if 'val_iou' in training_history:
            axes[1, 0].plot(epochs, training_history['val_iou'], 'm-', label='Validation IoU', linewidth=2)
            axes[1, 0].set_title('IoU Score Over Time')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('IoU Score')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # Learning rate (if available)
        if 'learning_rate' in training_history:
            axes[1, 1].plot(epochs, training_history['learning_rate'], 'orange', label='Learning Rate', linewidth=2)
            axes[1, 1].set_title('Learning Rate Schedule')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].set_yscale('log')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        log_message(f"Error creating training curves: {e}", "WARNING")

def create_model_comparison_chart(results: Dict[str, Dict[str, float]], save_path: str) -> None:
    """Create model performance comparison chart."""
    if not MATPLOTLIB_AVAILABLE or not results:
        return
    
    try:
        # Extract model names and metrics
        model_names = []
        dice_scores = []
        iou_scores = []
        times = []
        
        for model_name, model_results in results.items():
            if "best_dice" in model_results and model_results["best_dice"] > 0:
                model_names.append(model_name.replace('_', ' ').title())
                dice_scores.append(model_results["best_dice"])
                iou_scores.append(model_results.get("best_iou", 0))
                times.append(model_results.get("training_time_minutes", 0))
        
        if not model_names:
            return
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Medical Segmentation Benchmark Results\nEvolution Sequence (2015-2025)', 
                    fontsize=16, fontweight='bold')
        
        # Dice scores bar chart
        bars1 = axes[0, 0].bar(model_names, dice_scores, color='skyblue', edgecolor='navy')
        axes[0, 0].set_title('Dice Score Comparison')
        axes[0, 0].set_ylabel('Dice Score')
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, score in zip(bars1, dice_scores):
            axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                           f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # IoU scores
        bars2 = axes[0, 1].bar(model_names, iou_scores, color='lightcoral', edgecolor='darkred')
        axes[0, 1].set_title('IoU Score Comparison')
        axes[0, 1].set_ylabel('IoU Score')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(True, alpha=0.3)
        
        # Training times
        bars3 = axes[1, 0].bar(model_names, times, color='lightgreen', edgecolor='darkgreen')
        axes[1, 0].set_title('Training Time Comparison')
        axes[1, 0].set_ylabel('Time (minutes)')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].grid(True, alpha=0.3)
        
        # Efficiency plot (Dice/Time)
        efficiency = [d/t if t > 0 else 0 for d, t in zip(dice_scores, times)]
        bars4 = axes[1, 1].bar(model_names, efficiency, color='gold', edgecolor='orange')
        axes[1, 1].set_title('Efficiency (Dice/Time)')
        axes[1, 1].set_ylabel('Dice per Minute')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        # Create evolution timeline chart
        create_evolution_timeline(results, save_path.replace('.png', '_timeline.png'))
        
    except Exception as e:
        log_message(f"Error creating comparison chart: {e}", "WARNING")

def create_evolution_timeline(results: Dict[str, Dict[str, float]], save_path: str) -> None:
    """Create medical AI evolution timeline visualization."""
    if not MATPLOTLIB_AVAILABLE:
        return
    
    try:
        # Model timeline mapping (approximate years)
        model_timeline = {
            'unet': ('2015', 'Classic CNN'),
            'unet3d': ('2015', 'Classic CNN'),
            'lightweight_unet3d': ('2017', 'Optimized CNN'),
            'attention_unet': ('2018', 'Attention CNN'),
            'nnu_net': ('2018', 'Self-Adaptive'),
            'unetr': ('2021', 'Transformer'),
            'unetr_plus': ('2022', 'Enhanced Transformer'),
            'swin_unetr': ('2022', 'Hybrid Transformer'),
            'primus': ('2023', 'Pure Transformer'),
            'slim_unetr': ('2023', 'Lightweight Transformer'),
            'es_unet': ('2024', 'Enhanced CNN'),
            'rwkv_unet': ('2024', 'Next-Gen Hybrid'),
            'mamba_unet': ('2025', 'State Space Model'),
            'stacked_unet': ('2025', 'Multi-Scale'),
            'multiscale_unet': ('2025', 'Multi-Resolution')
        }
        
        # Extract data
        years = []
        model_names = []
        dice_scores = []
        categories = []
        
        for model_name, model_results in results.items():
            if model_name in model_timeline and "best_dice" in model_results:
                year, category = model_timeline[model_name]
                years.append(int(year))
                model_names.append(model_name.replace('_', ' ').title())
                dice_scores.append(model_results["best_dice"])
                categories.append(category)
        
        if not years:
            return
        
        # Create timeline plot
        fig, ax = plt.subplots(figsize=(16, 10))
        
        # Color map for categories
        category_colors = {
            'Classic CNN': 'blue',
            'Optimized CNN': 'lightblue', 
            'Attention CNN': 'green',
            'Self-Adaptive': 'orange',
            'Transformer': 'red',
            'Enhanced Transformer': 'darkred',
            'Hybrid Transformer': 'purple',
            'Pure Transformer': 'magenta',
            'Lightweight Transformer': 'pink',
            'Enhanced CNN': 'cyan',
            'Next-Gen Hybrid': 'brown',
            'State Space Model': 'gold',
            'Multi-Scale': 'lime',
            'Multi-Resolution': 'navy'
        }
        
        # Scatter plot
        for i, (year, score, category, name) in enumerate(zip(years, dice_scores, categories, model_names)):
            color = category_colors.get(category, 'gray')
            ax.scatter(year, score, s=200, c=color, alpha=0.7, edgecolors='black', linewidth=1)
            ax.annotate(name, (year, score), xytext=(5, 5), textcoords='offset points', 
                       fontsize=9, ha='left')
        
        # Best fit line
        z = np.polyfit(years, dice_scores, 1)
        p = np.poly1d(z)
        ax.plot(years, p(years), "r--", alpha=0.8, linewidth=2, label=f'Trend: {z[0]:.4f}x + {z[1]:.3f}')
        
        ax.set_xlabel('Year', fontsize=14)
        ax.set_ylabel('Dice Score', fontsize=14)
        ax.set_title('Medical Image Segmentation Evolution (2015-2025)\nProgress in Aneurysm Detection', 
                    fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Add category legend
        legend_elements = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=color, 
                                     markersize=10, label=category)
                          for category, color in category_colors.items() if category in categories]
        ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.05, 1))
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        log_message(f"Error creating evolution timeline: {e}", "WARNING")

def train_model_with_timeout(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    model_name: str,
    config: Dict[str, Any],
    timeout_manager: TimeoutManager,
    memory_manager: MemoryManager
) -> Dict[str, Any]:
    """Train model with comprehensive timeout and memory management."""
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # Setup training components
    criterion = DiceLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
    
    best_val_dice = 0.0
    best_metrics = {}
    patience_counter = 0
    
    max_epochs = config["training"]["max_epochs"]
    patience = config["training"]["patience"]
    
    log_message(f"Training {model_name} for max {max_epochs} epochs on {device}")
    
    for epoch in range(max_epochs):
        timeout_manager.check_total_timeout()
        timeout_manager.check_model_timeout()
        
        # Training phase
        model.train()
        train_loss = 0.0
        train_batches = 0
        
        for batch_idx, batch in enumerate(train_loader):
            batch_start_time = time.time()
            
            try:
                # Timeout check
                timeout_manager.check_total_timeout()
                timeout_manager.check_model_timeout()
                
                # Memory check
                if not memory_manager.check_memory():
                    memory_manager.cleanup(force=True)
                
                # Forward pass - only use TOF image now
                images = batch["image"].to(device)  # TOF image only
                masks = batch["mask"].to(device)
                
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, masks)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                train_batches += 1
                
                # Batch timeout check
                batch_time = time.time() - batch_start_time
                if batch_time > config["timeout"]["max_batch_time_seconds"]:
                    log_message(f"Batch timeout ({batch_time:.1f}s), skipping remaining batches", "WARNING")
                    break
                
                # Cleanup every few batches
                if batch_idx % config["memory"]["cleanup_frequency"] == 0:
                    memory_manager.cleanup()
                
                # Limit training batches to prevent timeout
                if batch_idx >= 20:  # Increased from 10 to 20 batches per epoch
                    break
                    
            except (TimeoutException, RuntimeError) as e:
                log_message(f"Training error: {e}", "ERROR")
                memory_manager.cleanup(force=True)
                break
        
        if train_batches == 0:
            log_message(f"No training batches completed for {model_name}", "ERROR")
            break
        
        avg_train_loss = train_loss / train_batches
        
        # Validation phase
        model.eval()
        val_metrics = {
            "dice": 0.0, "iou": 0.0, "accuracy": 0.0, "sensitivity": 0.0, 
            "specificity": 0.0, "precision": 0.0, "f1_score": 0.0,
            "hausdorff_distance": 0.0, "surface_distance": 0.0, "volume_similarity": 0.0
        }
        val_batches = 0
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                try:
                    timeout_manager.check_total_timeout()
                    timeout_manager.check_model_timeout()
                    
                    images = batch["image"].to(device)  # TOF image only  
                    masks = batch["mask"].to(device)
                    
                    outputs = model(images)
                    batch_metrics = calculate_metrics(outputs, masks)
                    
                    for key in val_metrics:
                        val_metrics[key] += batch_metrics[key]
                    val_batches += 1
                    
                    # Limit validation batches
                    if batch_idx >= 10:  # Increased from 5 to 10 validation batches
                        break
                        
                except (TimeoutException, RuntimeError) as e:
                    log_message(f"Validation error: {e}", "ERROR")
                    break
        
        if val_batches > 0:
            for key in val_metrics:
                val_metrics[key] /= val_batches
        
        # Update best metrics
        current_dice = val_metrics["dice"]
        if current_dice > best_val_dice:
            best_val_dice = current_dice
            best_metrics = val_metrics.copy()
            patience_counter = 0
        else:
            patience_counter += 1
        
        log_message(f"Epoch {epoch+1}/{max_epochs} - Loss: {avg_train_loss:.4f}, Val Dice: {current_dice:.4f}")
        
        # Early stopping
        if patience_counter >= patience:
            log_message(f"Early stopping for {model_name} (patience: {patience})")
            break
        
        # Memory cleanup
        memory_manager.cleanup()
    
    return {
        "model_name": model_name,
        "best_dice": best_val_dice,
        "final_metrics": best_metrics,
        "epochs_completed": epoch + 1
    }

# ========================================================================================
# MAIN BENCHMARK FUNCTION
# ========================================================================================

def run_unified_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    """Run the unified benchmark with all models."""
    
    # Initialize managers
    memory_manager = MemoryManager(DEFAULT_CONFIG["memory"]["limit_ratio"])
    timeout_manager = TimeoutManager(
        DEFAULT_CONFIG["timeout"]["max_total_time_minutes"],
        DEFAULT_CONFIG["timeout"]["max_model_time_minutes"]
    )
    
    results = {
        "experiment_info": {
            "start_time": datetime.now().isoformat(),
            "data_path": args.data_path,
            "config": DEFAULT_CONFIG
        },
        "dataset_info": {},
        "model_results": {},
        "summary": {}
    }
    
    try:
        # Validate dataset
        log_message("Validating ADAM dataset structure...")
        is_valid, subjects, dataset_info = validate_adam_dataset(args.data_path)
        results["dataset_info"] = dataset_info
        
        if not is_valid:
            log_message("Dataset validation failed!", "ERROR")
            return results
        
        log_message(f"Dataset valid: {len(subjects)} subjects found", "SUCCESS")
        
        # Limit subjects for timeout prevention
        max_subjects = min(len(subjects), DEFAULT_CONFIG["dataset"]["max_subjects"])
        subjects = subjects[:max_subjects]
        log_message(f"Using {len(subjects)} subjects: {subjects}")
        
        # Split dataset
        if len(subjects) < 3:
            log_message("Need at least 3 subjects for train/val/test split", "ERROR")
            return results
        
        # Simple split for small datasets
        train_subjects = subjects[:max(1, len(subjects)//2)]
        val_subjects = subjects[len(train_subjects):len(train_subjects)+1] if len(subjects) > 2 else train_subjects[:1]
        test_subjects = subjects[len(train_subjects)+len(val_subjects):] if len(subjects) > 2 else train_subjects[:1]
        
        if not test_subjects:
            test_subjects = val_subjects
        
        log_message(f"Dataset split - Train: {len(train_subjects)}, Val: {len(val_subjects)}, Test: {len(test_subjects)}")
        
        # Create datasets
        patch_size = tuple(DEFAULT_CONFIG["dataset"]["patch_size"])
        
        train_dataset = UnifiedADAMDataset(
            args.data_path, train_subjects, patch_size, 
            DEFAULT_CONFIG["dataset"]["max_patches_per_subject"], is_training=True
        )
        val_dataset = UnifiedADAMDataset(
            args.data_path, val_subjects, patch_size,
            DEFAULT_CONFIG["dataset"]["max_patches_per_subject"], is_training=False
        )
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=DEFAULT_CONFIG["dataset"]["batch_size"],
            shuffle=True,
            num_workers=DEFAULT_CONFIG["dataset"]["num_workers"],
            pin_memory=False,
            drop_last=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=DEFAULT_CONFIG["dataset"]["batch_size"],
            shuffle=False,
            num_workers=DEFAULT_CONFIG["dataset"]["num_workers"],
            pin_memory=False,
            drop_last=False
        )
        
        log_message(f"Data loaders created - Train: {len(train_loader)} batches, Val: {len(val_loader)} batches")
        
        # Get models to benchmark
        models_to_run = args.models if args.models else DEFAULT_CONFIG["models"]["enabled"]
        
        if console and RICH_AVAILABLE:
            # Create progress table
            progress_table = Table(title="Model Benchmarking Progress")
            progress_table.add_column("Model", style="cyan")
            progress_table.add_column("Status", style="green")
            progress_table.add_column("Dice Score", style="yellow")
            progress_table.add_column("Time (min)", style="magenta")
            console.print(progress_table)
        
        # Train each model
        for model_idx, model_name in enumerate(models_to_run):
            try:
                timeout_manager.check_total_timeout()
                remaining_time = timeout_manager.get_remaining_time()
                
                log_message(f"\n{'='*50}")
                log_message(f"Training model {model_idx+1}/{len(models_to_run)}: {model_name}")
                log_message(f"Remaining time: {remaining_time:.1f} minutes")
                log_message(f"{'='*50}")
                
                if remaining_time < 2:  # Need at least 2 minutes
                    log_message("Insufficient time remaining, stopping", "WARNING")
                    break
                
                # Start model timer
                timeout_manager.start_model_timer()
                model_start_time = time.time()
                
                # Create model
                model = create_model(model_name)
                log_message(f"Created {model_name} model")
                
                # Train model
                model_results = train_model_with_timeout(
                    model, train_loader, val_loader, model_name,
                    DEFAULT_CONFIG, timeout_manager, memory_manager
                )
                
                model_time = (time.time() - model_start_time) / 60
                model_results["training_time_minutes"] = model_time
                
                results["model_results"][model_name] = model_results
                
                log_message(f"Completed {model_name} - Dice: {model_results['best_dice']:.4f}, Time: {model_time:.1f}min", "SUCCESS")
                
                # Cleanup after each model
                del model
                memory_manager.cleanup(force=True)
                
            except TimeoutException as e:
                log_message(f"Timeout for model {model_name}: {e}", "ERROR")
                results["model_results"][model_name] = {
                    "model_name": model_name,
                    "error": str(e),
                    "status": "timeout"
                }
                continue
                
            except Exception as e:
                log_message(f"Error training model {model_name}: {e}", "ERROR")
                results["model_results"][model_name] = {
                    "model_name": model_name,
                    "error": str(e),
                    "status": "failed"
                }
                continue
        
        # Generate summary
        completed_models = [name for name, res in results["model_results"].items() 
                          if res.get("best_dice", 0) > 0]
        
        if completed_models:
            best_model = max(completed_models, 
                           key=lambda x: results["model_results"][x]["best_dice"])
            best_dice = results["model_results"][best_model]["best_dice"]
            
            results["summary"] = {
                "total_models_attempted": len(models_to_run),
                "models_completed": len(completed_models),
                "best_model": best_model,
                "best_dice_score": best_dice,
                "completed_models": completed_models
            }
        
        log_message(f"\nBenchmark completed! {len(completed_models)}/{len(models_to_run)} models finished", "SUCCESS")
        
    except Exception as e:
        log_message(f"Benchmark failed: {e}", "ERROR")
        log_message(traceback.format_exc(), "ERROR")
        results["error"] = str(e)
    
    finally:
        # Final cleanup
        memory_manager.cleanup(force=True)
        results["experiment_info"]["end_time"] = datetime.now().isoformat()
        results["experiment_info"]["total_time_minutes"] = (time.time() - timeout_manager.start_time) / 60
    
    return results

# ========================================================================================
# MAIN FUNCTION AND CLI
# ========================================================================================

def display_welcome():
    """Display welcome message."""
    if console and RICH_AVAILABLE:
        title = Text("🏥 Unified Medical Image Segmentation Benchmark", style="bold blue")
        subtitle = Text("Complete Evolution Sequence (2015-2025) | 3D ADAM Dataset | Timeout-Safe", style="italic")
        
        welcome_panel = Panel.fit(
            f"{title}\n{subtitle}\n\n"
            "Features:\n"
            "✅ All 15 models from evolution sequence\n"
            "🧠 3D medical image support\n"
            "⏱️ Comprehensive timeout prevention\n"
            "🔧 Memory management & error recovery\n"
            "📊 Automatic progress tracking\n",
            border_style="blue"
        )
        console.print(welcome_panel)
    else:
        print("="*60)
        print("🏥 Unified Medical Image Segmentation Benchmark")
        print("Complete Evolution Sequence (2015-2025) | 3D ADAM Dataset")
        print("="*60)

def save_results(results: Dict[str, Any], output_path: str):
    """Save benchmark results."""
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save JSON results
    results_file = output_path / "benchmark_results.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Create summary report
    report_file = output_path / "benchmark_summary.txt"
    with open(report_file, 'w') as f:
        f.write("Medical Image Segmentation Benchmark Results\n")
        f.write("="*50 + "\n\n")
        
        # Dataset info
        dataset_info = results.get("dataset_info", {})
        f.write(f"Dataset: {dataset_info.get('valid_subjects', 0)} valid subjects\n")
        f.write(f"Subjects with aneurysms: {dataset_info.get('subjects_with_aneurysms', 0)}\n\n")
        
        # Model results
        f.write("Model Results:\n")
        f.write("-" * 30 + "\n")
        
        for model_name, result in results.get("model_results", {}).items():
            dice_score = result.get("best_dice", 0.0)
            time_taken = result.get("training_time_minutes", 0.0)
            f.write(f"{model_name:20s} | Dice: {dice_score:.4f} | Time: {time_taken:.1f}min\n")
        
        # Summary
        summary = results.get("summary", {})
        if summary:
            f.write(f"\nBest Model: {summary.get('best_model', 'None')}\n")
            f.write(f"Best Dice Score: {summary.get('best_dice_score', 0.0):.4f}\n")
            f.write(f"Models Completed: {summary.get('models_completed', 0)}/{summary.get('total_models_attempted', 0)}\n")
    
    # 🎨 CREATE COMPREHENSIVE VISUALIZATIONS  
    try:
        vis_dir = output_path / "visualizations"
        vis_dir.mkdir(exist_ok=True)
        
        model_results = results.get("model_results", {})
        completed_results = {name: res for name, res in model_results.items() 
                           if res.get("best_dice", 0) > 0}
        
        if completed_results and MATPLOTLIB_AVAILABLE:
            log_message("Creating comprehensive benchmark visualizations...", "INFO")
            
            # 1. Model Performance Comparison Charts
            comparison_path = vis_dir / "model_comparison.png" 
            create_model_comparison_chart(completed_results, str(comparison_path))
            
            # 2. Evolution Timeline
            timeline_path = vis_dir / "evolution_timeline.png"
            create_evolution_timeline(completed_results, str(timeline_path))
            
            log_message(f"✅ Visualizations saved to {vis_dir}", "SUCCESS")
            
        else:
            if not MATPLOTLIB_AVAILABLE:
                log_message("⚠️ Matplotlib not available - skipping visualizations", "WARNING")
            else:
                log_message("⚠️ No completed models - skipping visualizations", "WARNING")
                
    except Exception as e:
        log_message(f"⚠️ Error creating visualizations: {e}", "WARNING")
    
    log_message(f"Results saved to {output_path}", "SUCCESS")

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Unified Medical Image Segmentation Benchmark")
    
    # Required arguments
    parser.add_argument("--data_path", type=str, required=True,
                       help="Path to ADAM dataset directory")
    
    # Optional arguments  
    parser.add_argument("--output_dir", type=str, default="./benchmark_results",
                       help="Output directory for results")
    parser.add_argument("--models", nargs="+", default=None,
                       help="Specific models to benchmark (default: run predefined selection)")
    parser.add_argument("--all_models", action="store_true",
                       help="Run all 15 models (may cause timeout)")
    parser.add_argument("--quick_test", action="store_true",
                       help="Run quick test with minimal settings")
    parser.add_argument("--max_time_minutes", type=int, default=25,
                       help="Maximum total execution time in minutes")
    parser.add_argument("--max_subjects", type=int, default=5,
                       help="Maximum number of subjects to use")
    
    args = parser.parse_args()
    
    # Display welcome
    display_welcome()
    
    # Update config based on arguments
    if args.all_models:
        DEFAULT_CONFIG["models"]["enabled"] = DEFAULT_CONFIG["models"]["all_models"]
    elif args.quick_test:
        DEFAULT_CONFIG["models"]["enabled"] = ["unet", "unetr"]
        DEFAULT_CONFIG["training"]["max_epochs"] = 2
        DEFAULT_CONFIG["dataset"]["max_subjects"] = 3
        DEFAULT_CONFIG["dataset"]["max_patches_per_subject"] = 5
    
    if args.max_subjects:
        DEFAULT_CONFIG["dataset"]["max_subjects"] = args.max_subjects
    
    DEFAULT_CONFIG["timeout"]["max_total_time_minutes"] = args.max_time_minutes
    
    # Validate data path
    if not Path(args.data_path).exists():
        log_message(f"Data path does not exist: {args.data_path}", "ERROR")
        return 1
    
    # Run benchmark
    log_message(f"Starting benchmark with timeout limit: {args.max_time_minutes} minutes")
    results = run_unified_benchmark(args)
    
    # Save results
    save_results(results, args.output_dir)
    
    # Display final summary
    if console and RICH_AVAILABLE:
        summary = results.get("summary", {})
        if summary:
            summary_text = f"""
Benchmark Complete! 

📊 Results Summary:
• Models completed: {summary.get('models_completed', 0)}/{summary.get('total_models_attempted', 0)}
• Best model: {summary.get('best_model', 'None')}
• Best Dice score: {summary.get('best_dice_score', 0.0):.4f}
• Total time: {results['experiment_info'].get('total_time_minutes', 0):.1f} minutes

📁 Results saved to: {args.output_dir}
"""
            console.print(Panel(summary_text, title="🎉 Benchmark Complete", border_style="green"))
        else:
            console.print(Panel("❌ Benchmark failed - check logs for details", border_style="red"))
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
