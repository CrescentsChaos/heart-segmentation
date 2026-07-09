"""Volumetric evaluation of HN-ResAtten-Net on the ACDC test split.

Per-class Dice, IoU, HD95 (same format as Mamba-SAM evaluation).

Example:
    python src/evaluate_hn_resatten.py --checkpoint checkpoints/hn_resatten_best.pth
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import get_config, FOREGROUND_CLASSES
from data import ACDCVolumeDataset, build_records, split_patients
from metrics import compute_metrics, aggregate_metrics
from models.hn_resatten_net import build_hn_resatten
from volume_inference import predict_volume_3d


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
    ap.add_argument("--checkpoint", type=str, default=cfg.hn_checkpoint)
    ap.add_argument("--variant", choices=["A", "B", "C", "D"], default=cfg.hn_variant)
    ap.add_argument("--split", choices=["test", "val", "train"], default="test")
    ap.add_argument("--overlap", type=float, default=0.25)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = build_records(cfg.training_dir, cfg.testing_dir)
    train_r, val_r, test_r = split_patients(
        records, cfg.train_ratio, cfg.val_ratio, cfg.split_seed)
    chosen = {"train": train_r, "val": val_r, "test": test_r}[args.split]
    ds = ACDCVolumeDataset(chosen, cfg)
    print(f"[hn-eval] {args.split} volumes: {len(ds)}")

    model = build_hn_resatten(
        variant=args.variant, base_filters=cfg.hn_base_filters).to(device)
    if os.path.exists(args.checkpoint):
        ck = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ck["model"], strict=False)
        print(f"[hn-eval] loaded {args.checkpoint} "
              f"(val best Dice {ck.get('best_dice', float('nan')):.4f})")
    else:
        print(f"[hn-eval] WARNING: checkpoint not found; using init weights.")
    model.eval()

    per_volume = []
    for i in range(len(ds)):
        item = ds[i]
        pred = predict_volume_3d(
            model, item["image"], tuple(cfg.patch_size), device,
            overlap=args.overlap, num_classes=cfg.num_classes)
        gt = item["label"].numpy()
        m = compute_metrics(pred, gt, FOREGROUND_CLASSES, spacing=cfg.spacing)
        per_volume.append(m)
        print(f"  [{i+1:02d}/{len(ds)}] {item['patient']}: "
              + " ".join(f"{k} {v['dice']:.3f}" for k, v in m.items()))

    agg = aggregate_metrics(per_volume)
    print("\n" + "=" * 40)
    print(f"HN-ResAtten-Net (variant {args.variant}) | ACDC {args.split} | {len(ds)} vols")
    print("=" * 40)
    print(format_table(agg))


if __name__ == "__main__":
    main()
