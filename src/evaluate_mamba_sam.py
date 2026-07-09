"""Volumetric evaluation of Mamba-SAM on the ACDC test split.

Reproduces the paper's Table 1 style report: per-class (RV, MYO, LV) Dice, IoU
and HD95, plus the mean. Predictions are produced slice-by-slice, stacked into a
3-D volume, resized back to the preprocessed volume grid, and compared to the
ground truth at 1.5 mm isotropic spacing.

Example:
    python src/evaluate_mamba_sam.py --checkpoint checkpoints/mamba_sam_best.pth
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import get_config, FOREGROUND_CLASSES, CLASS_NAMES
from data import ACDCVolumeDataset, build_records, split_patients
from metrics import compute_metrics, aggregate_metrics
from models.mamba_sam import DualBranchMambaSAM


@torch.no_grad()
def predict_volume(model, img_hwd, img_size, num_classes, device, batch=8):
    """img_hwd: (H, W, D) float tensor. Returns (H, W, D) int prediction."""
    H, W, D = img_hwd.shape
    preds = torch.zeros((H, W, D), dtype=torch.long)
    for start in range(0, D, batch):
        sl = img_hwd[..., start:start + batch]                    # (H,W,b)
        b = sl.shape[-1]
        x = sl.permute(2, 0, 1).unsqueeze(1).to(device).float()  # (b,1,H,W)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(x)                                     # (b,C,img,img)
        logits = F.interpolate(logits.float(), size=(H, W),
                               mode="bilinear", align_corners=False)
        p = logits.argmax(1).cpu()                                # (b,H,W)
        preds[..., start:start + b] = p.permute(1, 2, 0)
    return preds.numpy()


def format_table(agg):
    cols = ["Dice", "IoU", "HD95"]
    header = f"{'Class':<10} " + " ".join(f"{c:>8}" for c in cols)
    lines = [header, "-" * len(header)]
    for name in list(FOREGROUND_CLASSES.keys()) + ["Mean"]:
        m = agg[name]
        lines.append(f"{name:<10} {m['dice']:>8.3f} {m['iou']:>8.3f} {m['hd95']:>8.2f}")
    return "\n".join(lines)


def main():
    cfg = get_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str,
                    default=os.path.join(cfg.checkpoint_dir, "mamba_sam_best.pth"))
    ap.add_argument("--img-size", type=int, default=cfg.img_size)
    ap.add_argument("--split", choices=["test", "val", "train"], default="test")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.img_size = args.img_size

    records = build_records(cfg.training_dir, cfg.testing_dir)
    train_r, val_r, test_r = split_patients(
        records, cfg.train_ratio, cfg.val_ratio, cfg.split_seed)
    chosen = {"train": train_r, "val": val_r, "test": test_r}[args.split]
    ds = ACDCVolumeDataset(chosen, cfg)
    print(f"[eval] {args.split} volumes: {len(ds)}")

    model = DualBranchMambaSAM(
        num_classes=cfg.num_classes, img_size=cfg.img_size,
        sam_checkpoint=cfg.sam_checkpoint if os.path.exists(cfg.sam_checkpoint) else None,
        mamba_dim=cfg.mamba_dim, cba_embed_dim=cfg.cba_embed_dim,
        cba_heads=cfg.cba_heads, vmamba_depths=cfg.vmamba_depths,
        vmamba_dims=cfg.vmamba_dims, vmamba_patch_stride=cfg.vmamba_patch_stride,
        d_state=cfg.d_state).to(device)

    if os.path.exists(args.checkpoint):
        ck = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ck["model"], strict=False)
        print(f"[eval] loaded {args.checkpoint} "
              f"(val best Dice {ck.get('best_dice', float('nan')):.4f})")
    else:
        print(f"[eval] WARNING: checkpoint {args.checkpoint} not found; using init weights.")
    model.eval()

    per_volume = []
    for i in range(len(ds)):
        item = ds[i]
        pred = predict_volume(model, item["image"], cfg.img_size,
                              cfg.num_classes, device)
        gt = item["label"].numpy()
        m = compute_metrics(pred, gt, FOREGROUND_CLASSES, spacing=cfg.spacing)
        per_volume.append(m)
        print(f"  [{i+1:02d}/{len(ds)}] {item['patient']}: "
              + " ".join(f"{k} {v['dice']:.3f}" for k, v in m.items()))

    agg = aggregate_metrics(per_volume)
    print("\n" + "=" * 40)
    print(f"Mamba-SAM  |  ACDC {args.split} split  |  {len(ds)} volumes")
    print("=" * 40)
    print(format_table(agg))


if __name__ == "__main__":
    main()
