"""Loss functions for HN-ResAtten-Net (Thesis Revision Proposal Sec. 3.4).

L_total = L_Dice + λ1·L_wCE + λ2·L_nest + λ3·L_severity

Adapted for ACDC (RV / MYO / LV):
  L_nest penalises RV predictions outside the cardiac scaffold (MYO+LV field)
  and LV cavity predictions outside the myocardium envelope.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.hn_resatten_net import HNOutput


def _soft_dice_multiclass(logits: torch.Tensor, target: torch.Tensor,
                          num_classes: int, smooth: float = 1e-5) -> torch.Tensor:
    probs = F.softmax(logits, dim=1)
    target_1h = F.one_hot(target, num_classes).permute(0, 4, 1, 2, 3).float()
    dims = (0, 2, 3, 4)
    inter = (probs[:, 1:] * target_1h[:, 1:]).sum(dims)
    denom = probs[:, 1:].sum(dims) + target_1h[:, 1:].sum(dims)
    dice = (2 * inter + smooth) / (denom + smooth)
    return 1.0 - dice.mean()


def containment_loss_acdc(p_myo: torch.Tensor, p_lv: torch.Tensor,
                        p_rv_raw: torch.Tensor, p_scaffold: torch.Tensor) -> torch.Tensor:
    """Anatomy-constrained containment (N2), adapted for ACDC.

    Thesis (EMIDEC):  ReLU(p_scar − p_myo) + ReLU(p_mvo − p_scar)
    ACDC adaptation:  ReLU(p_lv − p_myo)  — LV cavity outside myocardium envelope
                      ReLU(p_rv_raw − p_scaffold) — RV outside cardiac field
    """
    lv_outside = F.relu(p_lv - p_myo)
    rv_outside = F.relu(p_rv_raw - p_scaffold)
    return (lv_outside.mean() + rv_outside.mean())


def target_volume_fractions(label: torch.Tensor) -> torch.Tensor:
    """Normalised RV / MYO / LV voxel fractions from integer label volume."""
    counts = torch.stack([
        (label == 1).sum(dim=(1, 2, 3)).float(),
        (label == 2).sum(dim=(1, 2, 3)).float(),
        (label == 3).sum(dim=(1, 2, 3)).float(),
    ], dim=1)
    return counts / counts.sum(dim=1, keepdim=True).clamp(min=1.0)


class HNResAttenLoss(nn.Module):
    def __init__(
        self,
        num_classes: int = 4,
        class_weights: tuple = (0.1, 1.0, 1.5, 1.0),   # bg, RV, MYO, LV
        ce_lambda: float = 1.0,
        nest_lambda: float = 0.5,
        severity_lambda: float = 0.1,
        use_containment: bool = True,
        use_severity: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.ce_lambda = ce_lambda
        self.nest_lambda = nest_lambda
        self.severity_lambda = severity_lambda
        self.use_containment = use_containment
        self.use_severity = use_severity
        self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32))

    def forward(self, output: HNOutput, target: torch.Tensor):
        """target: (B, H, W, D) integer labels."""
        logits = torch.clamp(output.logits.float(), -20.0, 20.0)
        dice = _soft_dice_multiclass(logits, target, self.num_classes)
        ce = F.cross_entropy(logits, target, weight=self.class_weights.to(logits.device))

        parts = {"dice_loss": float(dice.detach()), "ce_loss": float(ce.detach())}
        total = dice + self.ce_lambda * ce

        if (self.use_containment and output.p_myo is not None
                and output.p_lv is not None and output.p_rv_raw is not None):
            nest = containment_loss_acdc(
                output.p_myo.float(), output.p_lv.float(),
                output.p_rv_raw.float(), output.p_scaffold.float())
            total = total + self.nest_lambda * nest
            parts["nest_loss"] = float(nest.detach())

        if self.use_severity and output.severity is not None:
            tgt_frac = target_volume_fractions(target)
            sev = F.l1_loss(output.severity.float(), tgt_frac)
            total = total + self.severity_lambda * sev
            parts["severity_loss"] = float(sev.detach())

        parts["total"] = float(total.detach())
        return total, parts
