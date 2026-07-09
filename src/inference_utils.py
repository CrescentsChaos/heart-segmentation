"""Shared inference helpers (overlay PNG, native-space inversion)."""
from __future__ import annotations

import numpy as np
import torch
from monai.data import MetaTensor
from monai.transforms import Invertd


def invert_to_native(seg_hwd: np.ndarray, img_mt: MetaTensor, preprocess) -> np.ndarray:
    """Map a RAS / resampled prediction back to the original NIfTI voxel grid."""
    seg_mt = MetaTensor(
        torch.from_numpy(seg_hwd.astype(np.int16))[None],
        meta=img_mt.meta,
    )
    inverted = Invertd(
        keys="seg", transform=preprocess, orig_keys="image", nearest_interp=True,
    )({"seg": seg_mt, "image": img_mt})
    return inverted["seg"].squeeze(0).cpu().numpy().astype(np.uint8)


def best_label_slice(mask_hwd: np.ndarray) -> int:
    return int(np.argmax([(mask_hwd[..., k] > 0).sum() for k in range(mask_hwd.shape[-1])]))


def save_overlay_png(path: str, gray2d: np.ndarray, mask2d: np.ndarray, title: str):
    """Save a 2-D overlay; gray and mask must share the same 2-D grid."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, panel_title, show_mask in zip(axes, ("Image", title), (False, True)):
        ax.imshow(gray2d, cmap="gray", origin="lower", aspect="equal")
        if show_mask:
            m = np.ma.masked_where(mask2d == 0, mask2d)
            ax.imshow(m, cmap="jet", alpha=0.5, origin="lower", vmin=0, vmax=3)
        ax.set_title(panel_title)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
