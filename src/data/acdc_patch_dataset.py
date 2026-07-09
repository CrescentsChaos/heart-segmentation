"""3-D patch dataset for HN-ResAtten-Net training on ACDC volumes."""
from __future__ import annotations

import random
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .acdc_dataset import _Preprocessor


def _random_crop(img: np.ndarray, lab: np.ndarray, patch: Tuple[int, int, int],
                 rng: random.Random) -> Tuple[np.ndarray, np.ndarray]:
    """Extract a random 3-D patch; pad if volume is smaller than patch."""
    ph, pw, pd = patch
    H, W, D = img.shape

    pad_h = max(0, ph - H)
    pad_w = max(0, pw - W)
    pad_d = max(0, pd - D)
    if pad_h or pad_w or pad_d:
        img = np.pad(img, ((0, pad_h), (0, pad_w), (0, pad_d)), mode="constant")
        lab = np.pad(lab, ((0, pad_h), (0, pad_w), (0, pad_d)), mode="constant")
        H, W, D = img.shape

    max_h, max_w, max_d = H - ph, W - pw, D - pd
    fg = np.argwhere(lab > 0)
    if len(fg) > 0 and rng.random() < 0.8:
        cz, cy, cx = fg[rng.randint(0, len(fg) - 1)]
        sh = int(np.clip(cz - ph // 2, 0, max_h))
        sw = int(np.clip(cy - pw // 2, 0, max_w))
        sd = int(np.clip(cx - pd // 2, 0, max_d))
    else:
        sh = rng.randint(0, max_h) if max_h > 0 else 0
        sw = rng.randint(0, max_w) if max_w > 0 else 0
        sd = rng.randint(0, max_d) if max_d > 0 else 0

    return (
        img[sh:sh + ph, sw:sw + pw, sd:sd + pd],
        lab[sh:sh + ph, sw:sw + pw, sd:sd + pd],
    )


class ACDCPatchDataset(Dataset):
    """Random 3-D patches from preprocessed ACDC volumes (training / val)."""

    def __init__(self, records, cfg, patches_per_epoch: int = 0,
                 augment: bool = False, seed: int = 0):
        self.cfg = cfg
        self.records = records
        self.patch = tuple(cfg.patch_size)
        self.augment = augment
        self.rng = random.Random(seed)
        self.pre = _Preprocessor(cfg.spacing, cfg.lower_percentile, cfg.upper_percentile)
        self._cache: Dict[str, tuple] = {}
        self.patches_per_epoch = patches_per_epoch or max(64, len(records) * 32)

    def _get_volume(self, ri: int):
        key = self.records[ri]["image"]
        if key not in self._cache:
            self._cache[key] = self.pre(self.records[ri])
        return self._cache[key]

    def __len__(self):
        return self.patches_per_epoch

    def _augment3d(self, img: torch.Tensor, lab: torch.Tensor):
        """In-plane augmentation only — never swap W with D.

        img: (1, H, W, D)   lab: (H, W, D)
        """
        if self.rng.random() < 0.5:                          # flip H
            img = torch.flip(img, dims=[-3])
            lab = torch.flip(lab, dims=[-3])
        if self.rng.random() < 0.5:                          # flip W
            img = torch.flip(img, dims=[-2])
            lab = torch.flip(lab, dims=[-2])
        k = self.rng.randint(0, 3)
        if k:                                                # rotate in H–W plane
            img = torch.rot90(img, k, dims=[-3, -2])
            lab = torch.rot90(lab, k, dims=[-3, -2])
        return img.contiguous(), lab.contiguous()

    def __getitem__(self, _idx):
        ri = self.rng.randint(0, len(self.records) - 1)
        img, lab = self._get_volume(ri)
        img_p, lab_p = _random_crop(img, lab, self.patch, self.rng)
        x = torch.from_numpy(img_p)[None]                       # (1,H,W,D)
        y = torch.from_numpy(lab_p.astype(np.int64))            # (H,W,D)
        if self.augment:
            x, y = self._augment3d(x, y)
        ph, pw, pd = self.patch
        assert x.shape == (1, ph, pw, pd) and y.shape == (ph, pw, pd), (
            f"patch shape mismatch: image {tuple(x.shape)} label {tuple(y.shape)} "
            f"expected (1,{ph},{pw},{pd}) / ({ph},{pw},{pd})")
        return {"image": x.float(), "label": y.long()}
