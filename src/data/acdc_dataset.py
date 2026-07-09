"""ACDC data pipeline for Mamba-SAM (LV / RV / MYO segmentation).

Preprocessing follows the paper (Sec. 3.3), implemented with MONAI:
    load NIfTI -> channel-first -> RAS orientation -> 1.5mm isotropic spacing
    -> intensity scaling of the 0.5-99.5 percentiles to [0, 1] -> foreground crop.

The dual-branch Mamba-SAM is a 2-D (slice-wise) model, so preprocessed volumes
are served either as individual axial slices (train / val) or as whole volumes
(test / inference). Patients are split 70 / 15 / 15 patient-wise (paper).
"""
from __future__ import annotations

import glob
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
    ScaleIntensityRangePercentilesd, CropForegroundd, EnsureTyped,
)


# --------------------------------------------------------------------------- #
# Patient discovery + split
# --------------------------------------------------------------------------- #
def _frame_pairs_for_patient(patient_dir: str) -> List[Dict[str, str]]:
    """Return image/label dicts for the ED and ES annotated frames."""
    pairs = []
    gts = sorted(glob.glob(os.path.join(patient_dir, "*_frame*_gt.nii.gz")))
    for gt in gts:
        img = gt.replace("_gt.nii.gz", ".nii.gz")
        if os.path.exists(img):
            pairs.append({"image": img, "label": gt,
                          "patient": os.path.basename(patient_dir)})
    return pairs


def build_records(training_dir: str, testing_dir: str) -> List[Dict[str, str]]:
    records = []
    for root in (training_dir, testing_dir):
        for patient_dir in sorted(glob.glob(os.path.join(root, "patient*"))):
            if os.path.isdir(patient_dir):
                records.extend(_frame_pairs_for_patient(patient_dir))
    return records


def split_patients(records: List[Dict[str, str]], train_ratio: float,
                   val_ratio: float, seed: int
                   ) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    patients = sorted({r["patient"] for r in records})
    rng = random.Random(seed)
    rng.shuffle(patients)
    n = len(patients)
    n_train = int(round(train_ratio * n))
    n_val = int(round(val_ratio * n))
    train_p = set(patients[:n_train])
    val_p = set(patients[n_train:n_train + n_val])
    test_p = set(patients[n_train + n_val:])

    def subset(pset):
        return [r for r in records if r["patient"] in pset]

    return subset(train_p), subset(val_p), subset(test_p)


# --------------------------------------------------------------------------- #
# Preprocessing (shared) with a small in-memory cache
# --------------------------------------------------------------------------- #
class _Preprocessor:
    def __init__(self, spacing, lo, hi):
        self.tf = Compose([
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            Spacingd(keys=["image", "label"], pixdim=spacing,
                     mode=("bilinear", "nearest")),
            ScaleIntensityRangePercentilesd(
                keys="image", lower=lo, upper=hi, b_min=0.0, b_max=1.0,
                clip=True, relative=False),
            CropForegroundd(keys=["image", "label"], source_key="image"),
            EnsureTyped(keys=["image", "label"]),
        ])

    def __call__(self, record) -> Tuple[np.ndarray, np.ndarray]:
        out = self.tf({"image": record["image"], "label": record["label"]})
        img = out["image"][0].cpu().numpy().astype(np.float32)   # (H, W, D)
        lab = out["label"][0].cpu().numpy().astype(np.uint8)     # (H, W, D)
        return img, lab


def _resize_slice(img2d: np.ndarray, lab2d: Optional[np.ndarray], size: int):
    """Resize a 2-D slice to (size, size): bilinear image, nearest label."""
    t = torch.from_numpy(img2d)[None, None].float()
    t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    img = t[0]                                                    # (1, size, size)
    lab = None
    if lab2d is not None:
        lt = torch.from_numpy(lab2d)[None, None].float()
        lt = F.interpolate(lt, size=(size, size), mode="nearest")
        lab = lt[0, 0].long()                                    # (size, size)
    return img, lab


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
class ACDCSliceDataset(Dataset):
    """Serves individual 2-D axial slices (for training / validation).

    ``foreground_only`` keeps only slices that contain at least one labelled
    structure (paper: "ensuring label presence").
    """

    def __init__(self, records, cfg, foreground_only=True, augment=False):
        self.cfg = cfg
        self.augment = augment
        self.pre = _Preprocessor(cfg.spacing, cfg.lower_percentile,
                                 cfg.upper_percentile)
        self._cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self.records = records

        # Build a flat index of (record_idx, z) slices.
        self.index: List[Tuple[int, int]] = []
        for ri, rec in enumerate(records):
            _, lab = self._get_volume(ri)
            D = lab.shape[-1]
            for z in range(D):
                if (not foreground_only) or (lab[..., z].max() > 0):
                    self.index.append((ri, z))

    def _get_volume(self, ri):
        rec = self.records[ri]
        key = rec["image"]
        if key not in self._cache:
            self._cache[key] = self.pre(rec)
        return self._cache[key]

    def __len__(self):
        return len(self.index)

    def _augment(self, img, lab):
        if random.random() < 0.5:                                # horizontal flip
            img = torch.flip(img, dims=[-1]); lab = torch.flip(lab, dims=[-1])
        if random.random() < 0.5:                                # vertical flip
            img = torch.flip(img, dims=[-2]); lab = torch.flip(lab, dims=[-2])
        k = random.randint(0, 3)                                 # 90-deg rotation
        if k:
            img = torch.rot90(img, k, dims=[-2, -1])
            lab = torch.rot90(lab, k, dims=[-2, -1])
        return img.contiguous(), lab.contiguous()

    def __getitem__(self, i):
        ri, z = self.index[i]
        img, lab = self._get_volume(ri)
        im2d, lb2d = _resize_slice(img[..., z], lab[..., z], self.cfg.img_size)
        if self.augment:
            im2d, lb2d = self._augment(im2d, lb2d)
        return {"image": im2d, "label": lb2d}


class ACDCVolumeDataset(Dataset):
    """Serves whole preprocessed volumes (for test-time volumetric evaluation)."""

    def __init__(self, records, cfg):
        self.cfg = cfg
        self.records = records
        self.pre = _Preprocessor(cfg.spacing, cfg.lower_percentile,
                                 cfg.upper_percentile)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        rec = self.records[i]
        img, lab = self.pre(rec)                                 # (H,W,D)
        return {
            "image": torch.from_numpy(img),                     # (H,W,D) float
            "label": torch.from_numpy(lab.astype(np.int64)),    # (H,W,D) long
            "patient": rec["patient"],
            "path": rec["image"],
        }
