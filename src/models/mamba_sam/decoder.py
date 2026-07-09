"""CNN decoder (paper Sec. 3.1, "CNN Decoder").

Upsamples the fused 1/16-resolution feature map back to full input resolution
using transposed convolutions and outputs per-pixel class logits (background,
RV, MYO, LV).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _UpBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.up(x))


class CNNDecoder(nn.Module):
    """1/16 -> 1/1 decoder. Four 2x upsampling stages."""

    def __init__(self, in_dim: int = 768, num_classes: int = 4,
                 dims=(256, 128, 64, 32)):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_dim, dims[0], kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dims[0]),
            nn.ReLU(inplace=True),
        )
        self.up1 = _UpBlock(dims[0], dims[1])   # /16 -> /8
        self.up2 = _UpBlock(dims[1], dims[2])   # /8  -> /4
        self.up3 = _UpBlock(dims[2], dims[3])   # /4  -> /2
        self.up4 = _UpBlock(dims[3], dims[3])   # /2  -> /1
        self.head = nn.Conv2d(dims[3], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        x = self.up4(x)
        return self.head(x)
