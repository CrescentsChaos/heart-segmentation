"""Combined Dice + Cross-Entropy loss (paper: L_total = L_Dice + L_CE)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceCELoss(nn.Module):
    """Multi-class soft Dice + Cross-Entropy.

    logits : (B, C, H, W)
    target : (B, H, W) with integer class ids in [0, C).
    Dice is averaged over the foreground classes (background excluded), matching
    how the paper reports RV / MYO / LV performance.
    """

    def __init__(self, num_classes: int, ce_lambda: float = 1.0,
                 smooth: float = 1e-5, include_background: bool = False):
        super().__init__()
        self.num_classes = num_classes
        self.ce_lambda = ce_lambda
        self.smooth = smooth
        self.include_background = include_background
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        ce = self.ce(logits, target)

        probs = F.softmax(logits, dim=1)
        target_1h = F.one_hot(target, self.num_classes).permute(0, 3, 1, 2).float()

        start = 0 if self.include_background else 1
        dims = (0, 2, 3)
        inter = (probs[:, start:] * target_1h[:, start:]).sum(dims)
        denom = probs[:, start:].sum(dims) + target_1h[:, start:].sum(dims)
        dice = (2 * inter + self.smooth) / (denom + self.smooth)
        dice_loss = 1.0 - dice.mean()

        total = dice_loss + self.ce_lambda * ce
        return total, {"dice_loss": dice_loss.item(), "ce_loss": ce.item()}
