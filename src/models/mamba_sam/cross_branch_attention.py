"""Cross-Branch Attention (CBA) fusion module (paper Sec. 3.1).

Multi-head cross-attention where the specialist VMamba features are the Query and
the frozen SAM features are the Key/Value:

    F_cba = softmax( (Q W_q)(K W_k)^T / sqrt(d_k) ) (V W_v)

The result is added residually to the SAM features:  F_fused = F_sam + F_cba.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CrossBranchAttention(nn.Module):
    def __init__(self, sam_dim: int = 768, mamba_dim: int = 384,
                 embed_dim: int = 256, num_heads: int = 8):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(mamba_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(sam_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(sam_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, sam_dim, bias=False)
        self.norm = nn.LayerNorm(sam_dim)

    def forward(self, f_sam: torch.Tensor, f_mamba: torch.Tensor) -> torch.Tensor:
        """f_sam:  (B, Csam, H, W)   f_mamba: (B, Cmamba, H, W)
        Returns fused (B, Csam, H, W)."""
        B, Csam, H, W = f_sam.shape
        L = H * W
        sam_tok = f_sam.flatten(2).transpose(1, 2)      # (B, L, Csam)
        mam_tok = f_mamba.flatten(2).transpose(1, 2)    # (B, L, Cmamba)

        q = self.q_proj(mam_tok)
        k = self.k_proj(sam_tok)
        v = self.v_proj(sam_tok)

        def split(t):
            return t.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        q, k, v = split(q), split(k), split(v)          # (B, heads, L, hd)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = attn @ v                                  # (B, heads, L, hd)
        out = out.transpose(1, 2).reshape(B, L, -1)
        out = self.out_proj(out)                        # (B, L, Csam)

        fused = self.norm(sam_tok + out)                # residual + norm
        return fused.transpose(1, 2).reshape(B, Csam, H, W)
