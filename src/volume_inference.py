"""Sliding-window 3-D volume inference for HN-ResAtten-Net."""
from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def predict_volume_3d(
    model,
    img_hwd: torch.Tensor,
    patch_size: Tuple[int, int, int],
    device: torch.device,
    overlap: float = 0.25,
    num_classes: int = 4,
) -> np.ndarray:
    """Predict a full volume via overlapping 3-D patches.

    img_hwd: (H, W, D) float tensor in preprocessed RAS space.
    Returns integer label volume (H, W, D).
    """
    model.eval()
    H, W, D = img_hwd.shape
    ph, pw, pd = patch_size
    sh = max(1, int(ph * (1 - overlap)))
    sw = max(1, int(pw * (1 - overlap)))
    sd = max(1, int(pd * (1 - overlap)))

    logits_sum = torch.zeros(num_classes, H, W, D, device=device)
    count = torch.zeros(1, H, W, D, device=device)

    def _positions(length: int, psize: int, step: int):
        if length <= psize:
            return [0]
        pos = list(range(0, length - psize + 1, step))
        if pos[-1] != length - psize:
            pos.append(length - psize)
        return pos

    img = img_hwd.to(device)
    for iz in _positions(D, pd, sd):
        for iy in _positions(W, pw, sw):
            for ix in _positions(H, ph, sh):
                patch = img[ix:ix + ph, iy:iy + pw, iz:iz + pd]
                # Pad patch if at boundary with smaller remaining region.
                pad = [0, 0, 0, 0, 0, 0]
                if patch.shape[0] < ph or patch.shape[1] < pw or patch.shape[2] < pd:
                    pad = [0, ph - patch.shape[0], 0, pw - patch.shape[1],
                           0, pd - patch.shape[2]]
                    patch = F.pad(patch, pad)
                x = patch.unsqueeze(0).unsqueeze(0)              # (1,1,H,W,D)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    out = model(x)
                if out.p_myo is not None:
                    fg = torch.cat([out.p_rv, out.p_myo, out.p_lv], dim=1).float()
                    bg = (1.0 - fg.max(dim=1, keepdim=True)[0]).clamp(min=0.0)
                    probs = torch.cat([bg, fg], dim=1)[0]          # (C,ph,pw,pd)
                else:
                    probs = F.softmax(out.logits.float(), dim=1)[0]
                if any(pad):
                    probs = probs[:, :ph - pad[1], :pw - pad[3], :pd - pad[5]]
                logits_sum[:, ix:ix + ph, iy:iy + pw, iz:iz + pd] += probs
                count[:, ix:ix + ph, iy:iy + pw, iz:iz + pd] += 1

    avg = logits_sum / count.clamp(min=1.0)
    return avg.argmax(0).cpu().numpy().astype(np.uint8)
