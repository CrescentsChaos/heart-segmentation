"""Mamba-SAM: Hybrid Mamba + SAM architecture for cardiac MRI segmentation.

Reference: Gholipour Shahraki, Rezaeian, Ghasemzadeh,
"A Hybrid Mamba-SAM Architecture for Efficient 3D Medical Image Segmentation"
(arXiv:2602.00650v1). This package implements the dual-branch variant (the
paper's best model) for ACDC LV / RV / MYO segmentation.
"""
from .mamba_sam import DualBranchMambaSAM
from .sam_encoder import FrozenSAMEncoder, download_sam_vit_b
from .vmamba import VMambaEncoder
from .cross_branch_attention import CrossBranchAttention
from .decoder import CNNDecoder

__all__ = [
    "DualBranchMambaSAM",
    "FrozenSAMEncoder",
    "download_sam_vit_b",
    "VMambaEncoder",
    "CrossBranchAttention",
    "CNNDecoder",
]
