"""Run HN-ResAtten-Net inference on a single ACDC frame (LV / RV / MYO).

Saves the same outputs as infer_mamba_sam.py:
  *_seg.nii.gz, *_RV.nii.gz, *_MYO.nii.gz, *_LV.nii.gz, *_overlay.png

Example:
    python src/infer_hn_resatten.py --image testing/patient101/patient101_frame01.nii.gz
"""
from __future__ import annotations

import argparse
import os
import sys

import nibabel as nib
import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import get_config, FOREGROUND_CLASSES
from inference_utils import best_label_slice, invert_to_native, save_overlay_png
from models.hn_resatten_net import build_hn_resatten
from volume_inference import predict_volume_3d

from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
    ScaleIntensityRangePercentilesd, EnsureTyped,
)


def _build_preprocess(cfg):
    return Compose([
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        Orientationd(keys=["image"], axcodes="RAS"),
        Spacingd(keys=["image"], pixdim=cfg.spacing, mode="bilinear"),
        ScaleIntensityRangePercentilesd(
            keys="image", lower=cfg.lower_percentile, upper=cfg.upper_percentile,
            b_min=0.0, b_max=1.0, clip=True),
        EnsureTyped(keys=["image"]),
    ])


def main():
    cfg = get_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--checkpoint", type=str, default=cfg.hn_checkpoint)
    ap.add_argument("--out", type=str, default=cfg.hn_pred_dir)
    ap.add_argument("--variant", choices=["A", "B", "C", "D"], default=cfg.hn_variant)
    ap.add_argument("--overlap", type=float, default=0.25)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    preprocess = _build_preprocess(cfg)
    data = preprocess({"image": args.image})
    img_mt = data["image"]
    img = img_mt[0].cpu().numpy().astype("float32")

    model = build_hn_resatten(
        variant=args.variant, base_filters=cfg.hn_base_filters).to(device)
    if os.path.exists(args.checkpoint):
        ck = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ck["model"], strict=False)
        print(f"[hn-infer] loaded {args.checkpoint}")
    else:
        print(f"[hn-infer] WARNING: no checkpoint; using init weights.")

    seg_proc = predict_volume_3d(
        model, torch.from_numpy(img), tuple(cfg.patch_size), device,
        overlap=args.overlap, num_classes=cfg.num_classes)

    orig = nib.load(args.image)
    seg_orig = invert_to_native(seg_proc, img_mt, preprocess)
    name = os.path.basename(args.image).replace(".nii.gz", "")

    nib.save(nib.Nifti1Image(seg_orig, orig.affine, orig.header),
             os.path.join(args.out, f"{name}_seg.nii.gz"))
    for cls_name, cls in FOREGROUND_CLASSES.items():
        binm = (seg_orig == cls).astype("uint8")
        nib.save(nib.Nifti1Image(binm, orig.affine, orig.header),
                 os.path.join(args.out, f"{name}_{cls_name}.nii.gz"))
    print(f"[hn-infer] saved masks to {args.out}")

    try:
        z = best_label_slice(seg_proc)
        out_png = os.path.join(args.out, f"{name}_overlay.png")
        save_overlay_png(out_png, img[..., z], seg_proc[..., z], "HN RV/MYO/LV overlay")
        print(f"[hn-infer] saved overlay -> {out_png}")
    except Exception as exc:
        print(f"[hn-infer] overlay skipped ({exc}).")


if __name__ == "__main__":
    main()
