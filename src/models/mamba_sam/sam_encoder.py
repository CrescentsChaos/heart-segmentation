"""Frozen SAM ViT-B image encoder (the paper's generalist branch).

We reuse the official ``segment_anything`` ViT-B image encoder, keep all ~90M
parameters frozen, and expose the *pre-neck* 768-d feature map (the paper's
"MambaSAM-Base (no neck)" configuration). Positional embeddings are interpolated
so the encoder can run at image sizes other than SAM's native 1024 (useful for
fitting an RTX 3060).
"""
from __future__ import annotations

import os
import urllib.request
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

SAM_VIT_B_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
SAM_VIT_B_FILENAME = "sam_vit_b_01ec64.pth"


def download_sam_vit_b(dst_dir: str) -> Optional[str]:
    """Download the SAM ViT-B checkpoint if not present. Returns path or None."""
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, SAM_VIT_B_FILENAME)
    if os.path.exists(dst) and os.path.getsize(dst) > 300_000_000:
        return dst
    try:
        print(f"[sam] downloading SAM ViT-B checkpoint -> {dst} (~375 MB) ...")
        urllib.request.urlretrieve(SAM_VIT_B_URL, dst)
        print("[sam] download complete.")
        return dst
    except Exception as exc:  # pragma: no cover - network dependent
        print(f"[sam] WARNING: could not download SAM checkpoint ({exc}).")
        print("[sam] Falling back to a randomly-initialised (still frozen) encoder.")
        return None


class FrozenSAMEncoder(nn.Module):
    """Wraps ``segment_anything`` ViT-B image encoder, frozen, pre-neck output."""

    def __init__(self, img_size: int = 1024, checkpoint: Optional[str] = None):
        super().__init__()
        try:
            from segment_anything import sam_model_registry
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "segment-anything is required: pip install segment-anything") from exc

        sam = sam_model_registry["vit_b"](checkpoint=checkpoint)
        self.encoder = sam.image_encoder          # ImageEncoderViT
        self.embed_dim = 768
        self.patch_size = 16
        self.native_size = self.encoder.img_size  # 1024
        self.img_size = img_size

        if img_size != self.native_size:
            self._resize_pos_embed(img_size)
            self.encoder.img_size = img_size

        # SAM expects inputs normalised with these ImageNet-style stats.
        self.register_buffer("pixel_mean",
                             torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1))
        self.register_buffer("pixel_std",
                             torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1))

        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.encoder.eval()

    def _resize_pos_embed(self, img_size: int) -> None:
        grid = img_size // self.patch_size
        pe = self.encoder.pos_embed.data            # (1, 64, 64, C)
        pe = pe.permute(0, 3, 1, 2)                  # (1, C, 64, 64)
        pe = F.interpolate(pe, size=(grid, grid), mode="bicubic", align_corners=False)
        pe = pe.permute(0, 2, 3, 1).contiguous()    # (1, grid, grid, C)
        self.encoder.pos_embed = nn.Parameter(pe, requires_grad=False)

    def train(self, mode: bool = True):  # keep encoder in eval even during training
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, H, W) in [0, 1]. Returns pre-neck (B, 768, H/16, W/16)."""
        x = x * 255.0
        x = (x - self.pixel_mean) / self.pixel_std

        enc = self.encoder
        x = enc.patch_embed(x)                       # (B, gh, gw, C)
        if enc.pos_embed is not None:
            x = x + enc.pos_embed
        for blk in enc.blocks:
            x = blk(x)
        # Return pre-neck features in channels-first layout.
        return x.permute(0, 3, 1, 2).contiguous()    # (B, C, gh, gw)
