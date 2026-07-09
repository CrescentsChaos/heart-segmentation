"""Segmentation metrics: per-class Dice, IoU and 95th-percentile Hausdorff (HD95).

These mirror the paper's evaluation (Sec. 4.1): DSC and IoU for overlap (higher
is better), HD95 in voxels/mm for boundary accuracy (lower is better). Metrics
are computed per foreground class (RV, MYO, LV) on 3-D label volumes.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree


def _binary_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = pred.sum(), gt.sum()
    if p == 0 and g == 0:
        return 1.0
    if p == 0 or g == 0:
        return 0.0
    inter = np.logical_and(pred, gt).sum()
    return 2.0 * inter / (p + g)


def _binary_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0
    inter = np.logical_and(pred, gt).sum()
    return inter / union


def _surface_points(mask: np.ndarray, spacing) -> np.ndarray:
    if mask.sum() == 0:
        return np.empty((0, mask.ndim))
    eroded = binary_erosion(mask, iterations=1)
    surface = np.logical_and(mask, np.logical_not(eroded))
    pts = np.argwhere(surface).astype(np.float64)
    return pts * np.asarray(spacing, dtype=np.float64)


def _hd95(pred: np.ndarray, gt: np.ndarray, spacing) -> float:
    ps, gs = _surface_points(pred, spacing), _surface_points(gt, spacing)
    if len(ps) == 0 or len(gs) == 0:
        return float("nan")
    d_pg = cKDTree(gs).query(ps)[0]
    d_gp = cKDTree(ps).query(gs)[0]
    return float(np.percentile(np.concatenate([d_pg, d_gp]), 95))


def compute_metrics(pred: np.ndarray, gt: np.ndarray,
                    foreground_classes: Dict[str, int],
                    spacing=(1.5, 1.5, 1.5)) -> Dict[str, Dict[str, float]]:
    """pred, gt: integer label volumes of identical shape."""
    results = {}
    for name, cls in foreground_classes.items():
        p = (pred == cls)
        g = (gt == cls)
        results[name] = {
            "dice": _binary_dice(p, g),
            "iou": _binary_iou(p, g),
            "hd95": _hd95(p, g, spacing),
        }
    return results


def aggregate_metrics(per_volume):
    """Average a list of per-volume metric dicts, ignoring NaN HD95 values."""
    classes = list(per_volume[0].keys())
    metrics = ["dice", "iou", "hd95"]
    agg = {c: {} for c in classes}
    for c in classes:
        for m in metrics:
            vals = [v[c][m] for v in per_volume if not np.isnan(v[c][m])]
            agg[c][m] = float(np.mean(vals)) if vals else float("nan")
    agg["Mean"] = {
        m: float(np.nanmean([agg[c][m] for c in classes])) for m in metrics
    }
    return agg
