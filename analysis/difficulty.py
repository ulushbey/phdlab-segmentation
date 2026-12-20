"""Per-image difficulty descriptors for the polyp test images (Paper 1).

area_frac : polyp area / image area                (small polyps are hard)
contrast  : CIELAB colour difference between a thin ring just inside and just outside the
            ground-truth boundary (low = boundary hard to see)
hf_ratio  : share of non-DC DCT energy above the normalised radius 0.25 in the grey image
            (image sharpness / texture; same cut-off as the frequency modules)
specular  : fraction of near-white, low-saturation pixels (specular highlights)

    python -m analysis.difficulty --data-root data --out results/analysis/difficulty.csv
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.fft import dctn

from phdlab.data import load_index, read_mask, read_rgb


def descriptors(args):
    image, mask_field, mode, subset, max_side = args
    img, m = read_rgb(image), read_mask(mask_field, mode)
    h, w = m.shape
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        size = (int(round(w * s)), int(round(h * s)))
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        m = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)
    if img.shape[:2] != m.shape:
        img = cv2.resize(img, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_AREA)
    out = {"subset": subset, "image_id": Path(image).stem, "area_frac": float(m.mean())}
    diag = float(np.hypot(*m.shape))
    if m.sum() > 0:
        r = max(3, int(round(0.015 * diag)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        inner = (m > 0) & ~(cv2.erode(m, k) > 0)
        outer = (cv2.dilate(m, k) > 0) & ~(m > 0)
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab[..., 0] *= 100.0 / 255.0
        lab[..., 1:] -= 128.0
        out["contrast"] = float(np.linalg.norm(lab[inner].mean(0) - lab[outer].mean(0))) if inner.any() and outer.any() else np.nan
    else:
        out["contrast"] = np.nan
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    e = dctn(g, norm="ortho") ** 2
    u = np.arange(256)[:, None] / 256.0
    v = np.arange(256)[None, :] / 256.0
    rad = np.sqrt(u ** 2 + v ** 2)
    e[0, 0] = 0.0
    out["hf_ratio"] = float(e[rad > 0.25].sum() / max(e.sum(), 1e-12))
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    out["specular"] = float(((hsv[..., 2] >= 230) & (hsv[..., 1] <= 40)).mean())
    out["log_area"] = float(np.log10(max(out["area_frac"], 1e-6)))
    return out


def compute(data_root, keys=("polyp", "bkai", "polypgen"), max_side=1024, procs=4):
    jobs = []
    for k in keys:
        try:
            idx = load_index(data_root, k)
        except FileNotFoundError:
            continue
        te = idx[idx.split == "test"]
        jobs += [(r.image, r["mask"], r.mask_mode, r.subset, max_side) for _, r in te.iterrows()]
    with ProcessPoolExecutor(max_workers=procs) as ex:
        rows = list(ex.map(descriptors, jobs, chunksize=16))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    df = compute(a.data_root, procs=a.procs)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.groupby("subset")[["area_frac", "contrast", "hf_ratio", "specular"]].median().round(4).to_string())


if __name__ == "__main__":
    main()
