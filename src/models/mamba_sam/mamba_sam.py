"""Dual-Branch Mamba-SAM (the paper's top-performing proposed model).

Assembles the four components described in Section 3.1:

    1. Frozen SAM ViT-B encoder      -> generalist features F_sam   (768-d)
    2. Trainable VMamba encoder      -> specialist features F_mamba (384-d)
    3. Cross-Branch Attention (CBA)  -> F_fused = F_sam + CBA(Q=F_mamba, KV=F_sam)
    4. CNN decoder                   -> per-pixel logits for {bg, RV, MYO, LV}

This corresponds to "MambaSAM-Base (no neck)", which the paper reports as the
best model overall and state-of-the-art on Myocardium (0.910) and LV (0.971).
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cross_branch_attention import CrossBranchAttention
from .decoder import CNNDecoder
from .sam_encoder import FrozenSAMEncoder
from .vmamba import VMambaEncoder


class DualBranchMambaSAM(nn.Module):
    def __init__(
        self,
        num_classes: int = 4,
        img_size: int = 512,
        sam_checkpoint: Optional[str] = None,
        mamba_dim: int = 384,
        cba_embed_dim: int = 256,
        cba_heads: int = 8,
        vmamba_depths=(2,),
        vmamba_dims=(192,),
        vmamba_patch_stride: int = 16,
        d_state: int = 16,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.img_size = img_size

        self.sam = FrozenSAMEncoder(img_size=img_size, checkpoint=sam_checkpoint)
        sam_dim = self.sam.embed_dim                             # 768

        self.vmamba = VMambaEncoder(
            in_chans=3, dims=list(vmamba_dims), depths=list(vmamba_depths),
            out_dim=mamba_dim, d_state=d_state, patch_stride=vmamba_patch_stride)

        self.cba = CrossBranchAttention(
            sam_dim=sam_dim, mamba_dim=mamba_dim,
            embed_dim=cba_embed_dim, num_heads=cba_heads)

        self.decoder = CNNDecoder(in_dim=sam_dim, num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1 or 3, H, W). Returns logits (B, num_classes, H, W)."""
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)                             # gray -> 3ch for SAM

        if x.shape[-1] != self.img_size or x.shape[-2] != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size),
                              mode="bilinear", align_corners=False)

        f_sam = self.sam(x)                                      # (B,768,H/16,W/16)
        f_mamba = self.vmamba(x)                                 # (B,384,H/16,W/16)

        if f_mamba.shape[-2:] != f_sam.shape[-2:]:
            f_mamba = F.interpolate(f_mamba, size=f_sam.shape[-2:],
                                    mode="bilinear", align_corners=False)

        f_fused = self.cba(f_sam, f_mamba)                      # (B,768,H/16,W/16)
        logits = self.decoder(f_fused)                          # (B,C,H,W)
        return logits

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def count_parameters(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable
