"""Per-image evaluation metrics.

Region : Dice, IoU (prediction thresholded at 0.5)
Pixel  : MAE (probability map)
SOD    : S-measure, mean E-measure, weighted F-measure (py_sod_metrics, one fresh object per
         image so values are per image)
Surface: HD95 (pixels) and NSD at a 2-pixel tolerance (Paper 2, Metrics Reloaded advice to
         pair an overlap metric with a boundary metric)

Edge cases: an empty prediction for a non-empty mask gets Dice=IoU=NSD=0 and HD95 = image
diagonal; empty prediction and empty mask gets Dice=IoU=NSD=1 and HD95 = 0.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

try:
    from py_sod_metrics import Emeasure, Smeasure, WeightedFmeasure
except ImportError:  # pragma: no cover
    Emeasure = Smeasure = WeightedFmeasure = None


def overlap(pred: np.ndarray, gt: np.ndarray):
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    dice = 1.0 if (2 * tp + fp + fn) == 0 else 2 * tp / (2 * tp + fp + fn)
    iou = 1.0 if (tp + fp + fn) == 0 else tp / (tp + fp + fn)
    return float(dice), float(iou)


def _boundary(m: np.ndarray) -> np.ndarray:
    return m & ~binary_erosion(m, structure=np.ones((3, 3), bool), border_value=0)


def surface(pred: np.ndarray, gt: np.ndarray, tol: float = 2.0):
    if not gt.any() and not pred.any():
        return 0.0, 1.0
    if not gt.any() or not pred.any():
        return float(np.hypot(*gt.shape)), 0.0
    bp, bg = _boundary(pred), _boundary(gt)
    d_pg = distance_transform_edt(~bg)[bp]
    d_gp = distance_transform_edt(~bp)[bg]
    hd95 = max(np.percentile(d_pg, 95), np.percentile(d_gp, 95))
    nsd = ((d_pg <= tol).sum() + (d_gp <= tol).sum()) / (d_pg.size + d_gp.size)
    return float(hd95), float(nsd)


def sod(prob: np.ndarray, gt: np.ndarray):
    pred_u8 = np.clip(prob * 255.0 + 0.5, 0, 255).astype(np.uint8)
    gt_u8 = gt.astype(np.uint8) * 255
    s, e, w = Smeasure(), Emeasure(), WeightedFmeasure()
    s.step(pred=pred_u8, gt=gt_u8)
    e.step(pred=pred_u8, gt=gt_u8)
    w.step(pred=pred_u8, gt=gt_u8)
    return float(s.get_results()["sm"]), float(e.get_results()["em"]["curve"].mean()), float(w.get_results()["wfm"])


def per_image(prob: np.ndarray, gt: np.ndarray, with_sod: bool = True, with_surface: bool = True, thr: float = 0.5) -> dict:
    gt = gt.astype(bool)
    pred = prob >= thr
    dice, iou = overlap(pred, gt)
    out = {"dice": dice, "iou": iou, "mae": float(np.abs(prob - gt).mean())}
    if with_sod and Smeasure is not None:
        out["sm"], out["em"], out["wfm"] = sod(prob, gt)
    if with_surface:
        out["hd95"], out["nsd"] = surface(pred, gt)
    return out
