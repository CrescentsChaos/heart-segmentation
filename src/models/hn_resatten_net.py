"""HN-ResAtten-Net: Hierarchical-Nested ResAtten Network (Thesis Revision Proposal).

Architecture (Section 3.3):
  N1 — ResAtten-3D-UNet backbone (Residual + SE + 3-D Attention Gates), unchanged
       encoder–decoder path.
  N2 — Hierarchical anatomy-constrained decoding: nested heads adapted for ACDC:
       Head A predicts MYO + LV cavity (anatomical scaffold).
       Head B predicts RV, gated by the cardiac scaffold from Head A.
       Containment loss enforces RV/LV predictions stay inside the cardiac field.
  N3 — Learned severity head: regresses normalised RV / MYO / LV volume fractions
       from shared decoder features (replaces hand-crafted post-processing).

Ablation flags mirror the thesis Table (configs A–D):
  use_nested_heads=False  → flat softmax head (baseline ResAtten-SE-3D-UNet)
  use_severity_head=False → skip N3 regression branch
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .res_att_unet3d import AttentionBlock, ResBlock


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
class SEBlock3D(nn.Module):
    """Squeeze-and-Excitation (Hu et al., 2018) for 3-D feature maps."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c = x.shape[:2]
        w = self.fc(self.pool(x).view(b, c)).view(b, c, 1, 1, 1)
        return x * w


class ResSEBlock(nn.Module):
    """Residual block followed by channel recalibration (Res + SE)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, reduction: int = 16):
        super().__init__()
        self.res = ResBlock(in_ch, out_ch, stride=stride)
        self.se = SEBlock3D(out_ch, reduction=reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.se(self.res(x))


# --------------------------------------------------------------------------- #
# N1 — Backbone
# --------------------------------------------------------------------------- #
class ResAttSEBackbone(nn.Module):
    """ResAtten-3D-UNet encoder–decoder with SE blocks (N1).

    Returns the high-resolution decoder feature map ``d1`` (B, C, H, W, D).
  """

    def __init__(self, in_channels: int = 1, base_filters: int = 16, se_reduction: int = 16):
        super().__init__()
        bf = base_filters
        Block = lambda i, o, s=1: ResSEBlock(i, o, stride=s, reduction=se_reduction)

        self.enc1 = Block(in_channels, bf)
        self.pool1 = nn.MaxPool3d(2, 2)
        self.enc2 = Block(bf, bf * 2)
        self.pool2 = nn.MaxPool3d(2, 2)
        self.enc3 = Block(bf * 2, bf * 4)
        self.pool3 = nn.MaxPool3d(2, 2)
        self.bottleneck = Block(bf * 4, bf * 8)

        self.up3 = nn.ConvTranspose3d(bf * 8, bf * 4, kernel_size=2, stride=2)
        self.att3 = AttentionBlock(F_g=bf * 4, F_l=bf * 4, F_int=bf * 2)
        self.dec3 = Block(bf * 8, bf * 4)

        self.up2 = nn.ConvTranspose3d(bf * 4, bf * 2, kernel_size=2, stride=2)
        self.att2 = AttentionBlock(F_g=bf * 2, F_l=bf * 2, F_int=bf)
        self.dec2 = Block(bf * 4, bf * 2)

        self.up1 = nn.ConvTranspose3d(bf * 2, bf, kernel_size=2, stride=2)
        self.att1 = AttentionBlock(F_g=bf, F_l=bf, F_int=max(1, bf // 2))
        self.dec1 = Block(bf * 2, bf)

        self.out_channels = bf

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))

        d3 = self.up3(b)
        d3 = torch.cat((self.att3(g=d3, x=e3), d3), dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat((self.att2(g=d2, x=e2), d2), dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat((self.att1(g=d1, x=e1), d1), dim=1)
        return self.dec1(d1)


# --------------------------------------------------------------------------- #
# N2 — Nested ACDC heads  (MYO+LV scaffold → gated RV)
# --------------------------------------------------------------------------- #
class NestedACDCHeads(nn.Module):
    """Hierarchical decoding for ACDC: MYO+LV scaffold, RV gated + contained."""

    def __init__(self, in_ch: int, mid_ch: int = 32):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Conv3d(in_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(mid_ch),
            nn.ReLU(inplace=True),
        )
        # Head A — anatomical scaffold: MYO (ch 0) + LV cavity (ch 1)
        self.head_a = nn.Conv3d(mid_ch, 2, kernel_size=1)
        # Head B — RV (gated by scaffold)
        self.head_b = nn.Conv3d(mid_ch, 1, kernel_size=1)
        self.mid_ch = mid_ch

    def forward(self, feat: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.shared(feat)
        logits_a = self.head_a(h)                          # (B,2,H,W,D)  myo, lv
        logits_b_raw = self.head_b(h)                      # (B,1,H,W,D)  rv (pre-gate)

        p_myo = torch.sigmoid(logits_a[:, 0:1])
        p_lv = torch.sigmoid(logits_a[:, 1:2])
        p_scaffold = torch.clamp(p_myo + p_lv, max=1.0)   # cardiac field
        p_rv_raw = torch.sigmoid(logits_b_raw)
        p_rv = p_rv_raw * p_scaffold                        # gated RV (inference / containment)

        # Stable training logits — use raw head outputs (no logit-of-probability,
        # which overflows to inf/nan under AMP when gated RV ≈ 0).
        fg_logits = torch.cat([logits_b_raw, logits_a], dim=1)
        bg_logit = -torch.amax(fg_logits, dim=1, keepdim=True) - 2.0
        logits_4 = torch.cat([
            bg_logit,
            logits_b_raw,
            logits_a[:, 0:1],
            logits_a[:, 1:2],
        ], dim=1)

        return {
            "logits": logits_4,
            "p_myo": p_myo,
            "p_lv": p_lv,
            "p_rv": p_rv,
            "p_rv_raw": p_rv_raw,
            "p_scaffold": p_scaffold,
            "shared": h,
        }


# --------------------------------------------------------------------------- #
# N3 — Learned severity head
# --------------------------------------------------------------------------- #
class SeverityHead(nn.Module):
    """Predicts normalised RV / MYO / LV volume fractions (N3)."""

    def __init__(self, in_ch: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(in_ch, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 3),
            nn.Sigmoid(),                                   # fractions in [0,1]
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat)                                # (B, 3)  rv,myo,lv


# --------------------------------------------------------------------------- #
# Full model
# --------------------------------------------------------------------------- #
@dataclass
class HNOutput:
    logits: torch.Tensor
    p_myo: Optional[torch.Tensor] = None
    p_lv: Optional[torch.Tensor] = None
    p_rv: Optional[torch.Tensor] = None
    p_rv_raw: Optional[torch.Tensor] = None
    p_scaffold: Optional[torch.Tensor] = None
    severity: Optional[torch.Tensor] = None

    def prediction(self) -> torch.Tensor:
        """Integer label map (B, H, W, D). Uses gated probs when nested heads are on."""
        if self.p_myo is not None:
            stacked = torch.cat([self.p_rv, self.p_myo, self.p_lv], dim=1)  # B,3,H,W,D
            best_prob, best_idx = stacked.max(dim=1)
            pred = best_idx + 1                                          # 1=RV,2=MYO,3=LV
            return torch.where(best_prob > 0.5, pred, torch.zeros_like(pred)).long()
        return self.logits.argmax(dim=1)


class HNResAttenNet(nn.Module):
    """HN-ResAtten-Net for ACDC multi-class cardiac segmentation."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 4,
        base_filters: int = 16,
        se_reduction: int = 16,
        nested_mid_ch: int = 32,
        use_nested_heads: bool = True,
        use_severity_head: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.use_nested_heads = use_nested_heads
        self.use_severity_head = use_severity_head

        self.backbone = ResAttSEBackbone(in_channels, base_filters, se_reduction)

        if use_nested_heads:
            self.nested = NestedACDCHeads(self.backbone.out_channels, nested_mid_ch)
            sev_in = nested_mid_ch
        else:
            self.flat_head = nn.Conv3d(self.backbone.out_channels, num_classes, 1)
            sev_in = self.backbone.out_channels

        if use_severity_head:
            self.severity_head = SeverityHead(sev_in)
        else:
            self.severity_head = None

    def forward(self, x: torch.Tensor) -> HNOutput:
        feat = self.backbone(x)

        if self.use_nested_heads:
            nested_out = self.nested(feat)
            logits = nested_out["logits"]
            sev_feat = nested_out["shared"]
            severity = self.severity_head(sev_feat) if self.severity_head else None
            return HNOutput(
                logits=logits,
                p_myo=nested_out["p_myo"],
                p_lv=nested_out["p_lv"],
                p_rv=nested_out["p_rv"],
                p_rv_raw=nested_out["p_rv_raw"],
                p_scaffold=nested_out["p_scaffold"],
                severity=severity,
            )

        logits = self.flat_head(feat)
        severity = self.severity_head(feat) if self.severity_head else None
        return HNOutput(logits=logits, severity=severity)

    def count_parameters(self) -> Tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


def build_hn_resatten(
    variant: str = "D",
    base_filters: int = 16,
    **kwargs,
) -> HNResAttenNet:
    """Build ablation configs A–D from the thesis proposal.

    A: flat head, no severity   (baseline ResAtten-SE-3D-UNet)
    B: nested heads only
    C: nested + severity (containment is a loss term, enabled in training)
    D: full HN-ResAtten-Net (nested + severity; containment via loss)
    """
    variants = {
        "A": dict(use_nested_heads=False, use_severity_head=False),
        "B": dict(use_nested_heads=True, use_severity_head=False),
        "C": dict(use_nested_heads=True, use_severity_head=True),
        "D": dict(use_nested_heads=True, use_severity_head=True),
    }
    if variant not in variants:
        raise ValueError(f"variant must be one of {list(variants)}")
    return HNResAttenNet(base_filters=base_filters, **variants[variant], **kwargs)
