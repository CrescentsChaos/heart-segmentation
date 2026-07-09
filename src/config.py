"""Central configuration for the Mamba-SAM ACDC segmentation project."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ACDC label convention (from the dataset ground-truth files).
CLASS_NAMES = ["Background", "RV", "MYO", "LV"]
NUM_CLASSES = 4
# label value -> class index (identity for ACDC: 0 bg, 1 RV, 2 MYO, 3 LV)
FOREGROUND_CLASSES = {"RV": 1, "MYO": 2, "LV": 3}


@dataclass
class Config:
    # ---- data ----
    training_dir: str = os.path.join(PROJECT_ROOT, "training")
    testing_dir: str = os.path.join(PROJECT_ROOT, "testing")
    num_classes: int = NUM_CLASSES
    spacing: Tuple[float, float, float] = (1.5, 1.5, 1.5)
    lower_percentile: float = 0.5
    upper_percentile: float = 99.5
    img_size: int = 256               # SAM input / decoder output resolution
    # 256 fits ACDC well (in-plane ~200-250px @1.5mm) and trains ~5x faster than
    # 512 on a 12GB GPU. SAM pos-embeds are interpolated to this size.
    # patient-wise split (paper: 70 / 15 / 15 over all 150 patients)
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    split_seed: int = 42

    # ---- model ----
    mamba_dim: int = 384
    cba_embed_dim: int = 256
    cba_heads: int = 8
    d_state: int = 16
    vmamba_depths: Tuple[int, ...] = (2,)
    vmamba_dims: Tuple[int, ...] = (192,)
    vmamba_patch_stride: int = 16

    # ---- training ----
    batch_size: int = 8
    grad_accum: int = 1               # effective batch = batch_size * grad_accum
    epochs: int = 60
    lr: float = 2e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 5
    grad_clip: float = 1.0
    amp: bool = True
    num_workers: int = 0              # Windows-safe default
    dice_ce_lambda: float = 1.0       # L = L_dice + lambda * L_ce

    # ---- io ----
    checkpoint_dir: str = os.path.join(PROJECT_ROOT, "checkpoints")
    sam_checkpoint: str = os.path.join(PROJECT_ROOT, "checkpoints",
                                       "sam_vit_b_01ec64.pth")
    cache_dir: str = os.path.join(PROJECT_ROOT, "checkpoints", "cache")
    seed: int = 42

    # ---- HN-ResAtten-Net (3-D) ----
    patch_size: Tuple[int, int, int] = (96, 96, 16)
    hn_base_filters: int = 16
    hn_variant: str = "D"              # A=flat, B=nested, C/D=full (see hn_resatten_net)
    hn_patches_per_epoch: int = 256
    hn_batch_size: int = 2
    hn_epochs: int = 80
    hn_lr: float = 1e-4
    hn_nest_lambda: float = 0.5
    hn_severity_lambda: float = 0.1
    hn_checkpoint: str = os.path.join(PROJECT_ROOT, "checkpoints", "hn_resatten_best.pth")
    hn_pred_dir: str = os.path.join(PROJECT_ROOT, "checkpoints", "predictions_hn")

    def __post_init__(self):
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)
        os.makedirs(self.hn_pred_dir, exist_ok=True)


def get_config() -> Config:
    return Config()
