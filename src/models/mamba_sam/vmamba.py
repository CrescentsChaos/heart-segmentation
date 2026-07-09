"""Trainable VMamba specialist encoder (the paper's Architecture 1 branch).

Implements the 2-D Selective Scan (SS2D) cross-scan of VMamba (Liu et al., 2024)
on top of the pure-PyTorch selective scan in :mod:`ssm`. A small hierarchical
encoder maps a single input slice to a specialist feature map at 1/16 resolution
with ``Dmamba`` channels (default 384, as in the paper), ready for fusion with
the frozen SAM features via Cross-Branch Attention.
"""
from __future__ import annotations

import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ssm import selective_scan


class SS2D(nn.Module):
    """2-D selective scan with 4 directional sweeps (VMamba core)."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 3,
                 expand: int = 1, dt_rank: int | None = None):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        self.dt_rank = dt_rank or max(1, math.ceil(d_model / 16))
        self.K = 4

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv2d = nn.Conv2d(self.d_inner, self.d_inner, kernel_size=d_conv,
                                padding=d_conv // 2, groups=self.d_inner, bias=True)

        # Per-direction projections, packed as parameters for a single einsum.
        self.x_proj_weight = nn.Parameter(
            torch.randn(self.K, self.dt_rank + d_state * 2, self.d_inner) * 0.02)
        self.dt_proj_weight = nn.Parameter(
            torch.randn(self.K, self.d_inner, self.dt_rank) * 0.02)
        self.dt_proj_bias = nn.Parameter(torch.zeros(self.K, self.d_inner))

        A = torch.arange(1, d_state + 1, dtype=torch.float32)
        A = A.view(1, 1, d_state).repeat(self.K, self.d_inner, 1)
        self.A_logs = nn.Parameter(torch.log(A))                 # (K, d_inner, N)
        self.Ds = nn.Parameter(torch.ones(self.K, self.d_inner))  # (K, d_inner)

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def _scan(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, d_inner, H, W) -> (B, d_inner, H, W)."""
        B, C, H, W = x.shape
        L = H * W

        # Build 4 scan orders: row-major fwd/bwd + column-major fwd/bwd.
        x_hwwh = torch.stack(
            [x.view(B, C, L), x.transpose(2, 3).contiguous().view(B, C, L)], dim=1)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)  # (B,4,C,L)

        x_dbl = torch.einsum("bkcl,kdc->bkdl", xs, self.x_proj_weight)
        dts, Bs, Cs = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("bkrl,kdr->bkdl", dts, self.dt_proj_weight)  # (B,4,C,L)

        A = -torch.exp(self.A_logs.float())                      # (K, C, N)

        ys = []
        for k in range(self.K):
            y = selective_scan(
                xs[:, k], dts[:, k], A[k], Bs[:, k], Cs[:, k], self.Ds[k],
                delta_bias=self.dt_proj_bias[k], delta_softplus=True)
            ys.append(y)                                          # (B, C, L)

        y0, y1, y2, y3 = ys
        # Undo the flips / transposes so every sweep is back in row-major order.
        y2 = torch.flip(y2, dims=[-1])
        y3 = torch.flip(y3, dims=[-1])
        y1 = y1.view(B, C, W, H).transpose(2, 3).contiguous().view(B, C, L)
        y3 = y3.view(B, C, W, H).transpose(2, 3).contiguous().view(B, C, L)
        y = y0 + y1 + y2 + y3
        return y.view(B, C, H, W)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, H, W, C)
        B, H, W, _ = x.shape
        xz = self.in_proj(x)                                     # (B,H,W,2*d_inner)
        x_in, z = xz.chunk(2, dim=-1)
        x_in = x_in.permute(0, 3, 1, 2).contiguous()            # (B, d_inner, H, W)
        x_in = F.silu(self.conv2d(x_in))
        y = self._scan(x_in)                                     # (B, d_inner, H, W)
        y = y.permute(0, 2, 3, 1).contiguous()                  # (B,H,W,d_inner)
        y = self.out_norm(y)
        y = y * F.silu(z)
        return self.out_proj(y)                                  # (B,H,W,d_model)


class VSSBlock(nn.Module):
    """Residual SS2D block with LayerNorm (channels-last)."""

    def __init__(self, dim: int, d_state: int = 16, drop_path: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.ss2d = SS2D(dim, d_state=d_state)
        self.drop_path = nn.Identity() if drop_path == 0 else nn.Dropout(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B,H,W,C)
        return x + self.drop_path(self.ss2d(self.norm(x)))


class PatchMerge(nn.Module):
    """2x spatial downsample + channel expansion (channels-last)."""

    def __init__(self, dim: int, out_dim: int):
        super().__init__()
        self.reduction = nn.Linear(4 * dim, out_dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B,H,W,C)
        B, H, W, C = x.shape
        x = x.view(B, H // 2, 2, W // 2, 2, C).permute(0, 1, 3, 2, 4, 5)
        x = x.reshape(B, H // 2, W // 2, 4 * C)
        return self.reduction(self.norm(x))


class VMambaEncoder(nn.Module):
    """Hierarchical VMamba specialist encoder.

    Input:  (B, in_chans, H, W)
    Output: (B, out_dim, H/16, W/16)  -- specialist feature map ``Fmamba``.
    """

    def __init__(self, in_chans: int = 3, dims: List[int] | None = None,
                 depths: List[int] | None = None, out_dim: int = 384,
                 d_state: int = 16, patch_stride: int = 8):
        super().__init__()
        dims = dims or [96, 192]
        depths = depths or [2, 2]
        assert len(dims) == len(depths)
        # Total downsampling (stem * per-stage /2) must reach 1/16 to match SAM.
        assert patch_stride * (2 ** (len(dims) - 1)) == 16, (
            "patch_stride * 2^(n_stages-1) must equal 16 so the specialist grid "
            "matches SAM's 1/16 feature grid.")

        # Stem: stride-``patch_stride`` patch embedding. Larger stride -> shorter
        # token sequences -> far less memory for the pure-PyTorch selective scan.
        self.patch_embed = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=patch_stride, stride=patch_stride),
        )
        self.pe_norm = nn.LayerNorm(dims[0])

        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for i, (dim, depth) in enumerate(zip(dims, depths)):
            blocks = nn.ModuleList([VSSBlock(dim, d_state=d_state) for _ in range(depth)])
            self.stages.append(blocks)
            if i < len(dims) - 1:
                self.downsamples.append(PatchMerge(dim, dims[i + 1]))
            else:
                self.downsamples.append(nn.Identity())

        self.final_proj = nn.Linear(dims[-1], out_dim)
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)                                  # (B, C, H/4, W/4)
        x = x.permute(0, 2, 3, 1).contiguous()                  # channels-last
        x = self.pe_norm(x)
        for blocks, down in zip(self.stages, self.downsamples):
            for blk in blocks:
                x = blk(x)
            x = down(x) if not isinstance(down, nn.Identity) else x
        x = self.final_proj(x)                                   # (B, H/16, W/16, out_dim)
        return x.permute(0, 3, 1, 2).contiguous()               # (B, out_dim, H/16, W/16)
