"""Compare HN-ResAtten-Net vs Mamba-SAM on the same ACDC split.

Runs volumetric evaluation for both models and writes a side-by-side table
to stdout and to checkpoints/model_comparison.md / .json.

Example:
    python src/compare_models.py --split test
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import get_config, FOREGROUND_CLASSES
from data import ACDCVolumeDataset, build_records, split_patients
from evaluate_mamba_sam import predict_volume as predict_mamba_volume
from metrics import aggregate_metrics, compute_metrics
from models.hn_resatten_net import build_hn_resatten
from models.mamba_sam import DualBranchMambaSAM
from volume_inference import predict_volume_3d


def _eval_mamba(model, ds, cfg, device):
    per_vol = []
    for i in range(len(ds)):
        item = ds[i]
        pred = predict_mamba_volume(
            model, item["image"], cfg.img_size, cfg.num_classes, device)
        m = compute_metrics(pred, item["label"].numpy(), FOREGROUND_CLASSES, cfg.spacing)
        per_vol.append(m)
        print(f"  [Mamba-SAM] {item['patient']}: "
              + " ".join(f"{k} {v['dice']:.3f}" for k, v in m.items()))
    return aggregate_metrics(per_vol)


def _eval_hn(model, ds, cfg, device, overlap):
    per_vol = []
    for i in range(len(ds)):
        item = ds[i]
        pred = predict_volume_3d(
            model, item["image"], tuple(cfg.patch_size), device,
            overlap=overlap, num_classes=cfg.num_classes)
        m = compute_metrics(pred, item["label"].numpy(), FOREGROUND_CLASSES, cfg.spacing)
        per_vol.append(m)
        print(f"  [HN-ResAtten] {item['patient']}: "
              + " ".join(f"{k} {v['dice']:.3f}" for k, v in m.items()))
    return aggregate_metrics(per_vol)


def _format_comparison(mamba_agg, hn_agg):
    lines = [
        "# Model Comparison: Mamba-SAM vs HN-ResAtten-Net",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "| Class | Mamba-SAM Dice | HN-ResAtten Dice | Mamba IoU | HN IoU | "
        "Mamba HD95 | HN HD95 |",
        "|-------|---------------|-----------------|-----------|--------|"
        "-----------|---------|",
    ]
    for cls in list(FOREGROUND_CLASSES.keys()) + ["Mean"]:
        ma, hn = mamba_agg[cls], hn_agg[cls]
        lines.append(
            f"| {cls} | {ma['dice']:.3f} | {hn['dice']:.3f} | "
            f"{ma['iou']:.3f} | {hn['iou']:.3f} | "
            f"{ma['hd95']:.2f} | {hn['hd95']:.2f} |"
        )
    return "\n".join(lines)


def main():
    cfg = get_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--mamba-checkpoint", default=os.path.join(cfg.checkpoint_dir, "mamba_sam_best.pth"))
    ap.add_argument("--hn-checkpoint", default=cfg.hn_checkpoint)
    ap.add_argument("--hn-variant", default=cfg.hn_variant)
    ap.add_argument("--overlap", type=float, default=0.25)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = build_records(cfg.training_dir, cfg.testing_dir)
    train_r, val_r, test_r = split_patients(
        records, cfg.train_ratio, cfg.val_ratio, cfg.split_seed)
    chosen = {"test": test_r, "val": val_r}[args.split]
    ds = ACDCVolumeDataset(chosen, cfg)
    print(f"[compare] {args.split} volumes: {len(ds)}")

    print("\n--- Mamba-SAM ---")
    mamba = DualBranchMambaSAM(
        num_classes=cfg.num_classes, img_size=cfg.img_size,
        sam_checkpoint=cfg.sam_checkpoint if os.path.exists(cfg.sam_checkpoint) else None,
        mamba_dim=cfg.mamba_dim, cba_embed_dim=cfg.cba_embed_dim,
        cba_heads=cfg.cba_heads, vmamba_depths=cfg.vmamba_depths,
        vmamba_dims=cfg.vmamba_dims, vmamba_patch_stride=cfg.vmamba_patch_stride,
        d_state=cfg.d_state).to(device)
    if os.path.exists(args.mamba_checkpoint):
        ck = torch.load(args.mamba_checkpoint, map_location=device)
        mamba.load_state_dict(ck["model"], strict=False)
        print(f"loaded Mamba-SAM: {args.mamba_checkpoint}")
    mamba.eval()
    mamba_agg = _eval_mamba(mamba, ds, cfg, device)

    print("\n--- HN-ResAtten-Net ---")
    hn = build_hn_resatten(
        variant=args.hn_variant, base_filters=cfg.hn_base_filters).to(device)
    if os.path.exists(args.hn_checkpoint):
        ck = torch.load(args.hn_checkpoint, map_location=device)
        hn.load_state_dict(ck["model"], strict=False)
        print(f"loaded HN-ResAtten: {args.hn_checkpoint}")
    hn.eval()
    hn_agg = _eval_hn(hn, ds, cfg, device, args.overlap)

    report = _format_comparison(mamba_agg, hn_agg)
    print("\n" + report)

    out_md = os.path.join(cfg.checkpoint_dir, "model_comparison.md")
    out_json = os.path.join(cfg.checkpoint_dir, "model_comparison.json")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(report)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"mamba_sam": mamba_agg, "hn_resatten": hn_agg}, f, indent=2)
    print(f"\n[compare] saved {out_md} and {out_json}")


if __name__ == "__main__":
    main()
