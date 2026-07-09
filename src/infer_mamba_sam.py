"""Run Mamba-SAM inference on a single ACDC frame and save segmentation masks.

Saves:
  * <out>/<name>_seg.nii.gz          multi-label mask (0 bg, 1 RV, 2 MYO, 3 LV)
  * <out>/<name>_RV.nii.gz           individual binary mask for RV
  * <out>/<name>_MYO.nii.gz          individual binary mask for MYO
  * <out>/<name>_LV.nii.gz           individual binary mask for LV
  * <out>/<name>_overlay.png         mid-slice overlay preview (if matplotlib)

The output masks are resampled back to the *original* image geometry so they can
be overlaid on the raw NIfTI in any viewer.

Example:
    python src/infer_mamba_sam.py --image testing/patient101/patient101_frame01.nii.gz
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import get_config, FOREGROUND_CLASSES
from models.mamba_sam import DualBranchMambaSAM

from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
    ScaleIntensityRangePercentilesd, EnsureTyped, Invertd,
)
from monai.data import MetaTensor
import nibabel as nib


def _build_preprocess(cfg):
    """MONAI pipeline used for inference (must match training geometry)."""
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


def _invert_to_native(seg_hwd: np.ndarray, img_mt: MetaTensor, preprocess) -> np.ndarray:
    """Map a RAS / 1.5 mm prediction back to the original NIfTI voxel grid."""
    seg_mt = MetaTensor(
        torch.from_numpy(seg_hwd.astype(np.int16))[None],
        meta=img_mt.meta,
    )
    inverted = Invertd(
        keys="seg", transform=preprocess, orig_keys="image", nearest_interp=True,
    )({"seg": seg_mt, "image": img_mt})
    return inverted["seg"].squeeze(0).cpu().numpy().astype(np.uint8)


def _best_label_slice(mask_hwd: np.ndarray) -> int:
    return int(np.argmax([(mask_hwd[..., k] > 0).sum() for k in range(mask_hwd.shape[-1])]))


def _save_overlay_png(path: str, gray2d: np.ndarray, mask2d: np.ndarray, title: str):
    """Save a 2-D overlay; gray and mask must already share the same 2-D grid."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, panel_title, show_mask in zip(axes, ("Image", title), (False, True)):
        # Do NOT transpose: MONAI RAS slices are already (row, col) for imshow.
        ax.imshow(gray2d, cmap="gray", origin="lower", aspect="equal")
        if show_mask:
            m = np.ma.masked_where(mask2d == 0, mask2d)
            ax.imshow(m, cmap="jet", alpha=0.5, origin="lower", vmin=0, vmax=3)
        ax.set_title(panel_title)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


@torch.no_grad()
def _predict(model, img_hwd, img_size, device, batch=8):
    H, W, D = img_hwd.shape
    preds = torch.zeros((H, W, D), dtype=torch.long)
    for s in range(0, D, batch):
        sl = img_hwd[..., s:s + batch]
        x = sl.permute(2, 0, 1).unsqueeze(1).to(device).float()
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(x)
        logits = F.interpolate(logits.float(), size=(H, W), mode="bilinear",
                               align_corners=False)
        preds[..., s:s + sl.shape[-1]] = logits.argmax(1).cpu().permute(1, 2, 0)
    return preds.numpy().astype(np.uint8)


def main():
    cfg = get_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="path to a *_frameXX.nii.gz image")
    ap.add_argument("--checkpoint", type=str,
                    default=os.path.join(cfg.checkpoint_dir, "mamba_sam_best.pth"))
    ap.add_argument("--out", type=str, default=os.path.join(cfg.checkpoint_dir, "predictions"))
    ap.add_argument("--img-size", type=int, default=cfg.img_size)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.img_size = args.img_size

    preprocess = _build_preprocess(cfg)
    data = preprocess({"image": args.image})
    img_mt = data["image"]
    img = img_mt[0].cpu().numpy().astype(np.float32)             # (H,W,D) @1.5mm RAS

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
        print(f"[infer] loaded {args.checkpoint}")
    else:
        print(f"[infer] WARNING: no checkpoint at {args.checkpoint}; using init weights.")
    model.eval()

    seg_proc = _predict(model, torch.from_numpy(img), cfg.img_size, device)  # @1.5mm

    # Invert RAS / resampled geometry back to the native NIfTI grid (not a naive
    # resize — orientation + spacing must be undone or overlays drift).
    orig = nib.load(args.image)
    seg_orig = _invert_to_native(seg_proc, img_mt, preprocess)

    name = os.path.basename(args.image).replace(".nii.gz", "")
    nib.save(nib.Nifti1Image(seg_orig, orig.affine, orig.header),
             os.path.join(args.out, f"{name}_seg.nii.gz"))
    for cls_name, cls in FOREGROUND_CLASSES.items():
        binm = (seg_orig == cls).astype(np.uint8)
        nib.save(nib.Nifti1Image(binm, orig.affine, orig.header),
                 os.path.join(args.out, f"{name}_{cls_name}.nii.gz"))
    print(f"[infer] saved masks to {args.out}")

    # PNG overlay: use the preprocessed slice grid (guaranteed aligned with seg_proc).
    try:
        z_proc = _best_label_slice(seg_proc)
        out_png = os.path.join(args.out, f"{name}_overlay.png")
        _save_overlay_png(
            out_png,
            gray2d=img[..., z_proc],
            mask2d=seg_proc[..., z_proc],
            title="RV/MYO/LV overlay",
        )
        print(f"[infer] saved overlay -> {out_png}")
    except Exception as exc:
        print(f"[infer] overlay skipped ({exc}).")


if __name__ == "__main__":
    main()
