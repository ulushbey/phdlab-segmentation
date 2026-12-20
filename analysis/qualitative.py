"""Qualitative figure from the saved seed-0 predictions (runs launched with --save-preds).

Paper 1 (picks the images where AFG-CS and the static gain differ most from the baseline):
    python -m analysis.qualitative --paper 1 --results results --data-root data --out results/analysis_p1
Paper 2 (two test images per dataset, MiT-B2 encoder, all decoders):
    python -m analysis.qualitative --paper 2 --results results --data-root data --out results/analysis_p2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from phdlab.data import load_index, read_mask, read_rgb

from . import plotting as P
from .common import load_results


def _find_run(results, pattern):
    for root in results:
        hits = sorted(p.parent for p in Path(root).rglob("summary.json") if p.parent.name == pattern)
        if hits:
            return hits[0]
    return None


def _overlay(img, mask, color):
    out = img.copy()
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, color, max(2, img.shape[0] // 180))
    return out


def grid(rows, cols, index, out, name, size=256):
    P.setup()
    fig, axes = P.plt.subplots(len(rows), len(cols) + 2, figsize=(1.25 * (len(cols) + 2), 1.25 * len(rows)))
    axes = np.atleast_2d(axes)
    for i, (subset, iid) in enumerate(rows):
        r = index[(index.subset == subset) & (index.image.map(lambda p: Path(p).stem) == iid)].iloc[0]
        img, gt = read_rgb(r.image), read_mask(r["mask"], r.mask_mode)
        img = cv2.resize(img, (size, size))
        gt = cv2.resize(gt, (size, size), interpolation=cv2.INTER_NEAREST)
        panels = [("Image", img), ("Ground truth", _overlay(img, gt, (0, 184, 148)))]
        for lab, run_dir in cols:
            pp = Path(run_dir) / "preds" / subset / f"{iid}.png"
            pr = cv2.imread(str(pp), cv2.IMREAD_GRAYSCALE) if pp.exists() else np.zeros_like(gt)
            pr = (cv2.resize(pr, (size, size), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
            inter, den = (pr & gt).sum(), pr.sum() + gt.sum()
            dice = 1.0 if den == 0 else 2 * inter / den
            panels.append((f"{lab}\nDice {dice:.2f}", _overlay(img, pr, (37, 125, 224))))
        for j, (t, im) in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0 or j >= 2:
                ax.set_title(t if i == 0 or j < 2 else t.split("\n")[-1], fontsize=6.5)
    P.save(fig, out, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", type=int, required=True)
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()
    if a.paper == 1:
        names = {"Baseline": "p1_polyp_mitb2_phd_s0", "FFE": "p1_polyp_mitb2_phd_ffe_s0", "AFG-CS": "p1_polyp_mitb2_phd_afg_cs_s0"}
        cols = [(k, _find_run(a.results, v)) for k, v in names.items()]
        cols = [(k, v) for k, v in cols if v is not None]
        per, _ = load_results(a.results)
        d = per[per.run.isin([Path(v).name for _, v in cols])]
        w = d.pivot_table(index=["subset", "image_id"], columns="run", values="dice")
        base, afg = names["Baseline"], names["AFG-CS"]
        w["gain"] = w.get(afg, np.nan) - w.get(base, np.nan)
        index = pd.concat([load_index(a.data_root, k) for k in ("polyp", "bkai", "polypgen") if (Path(a.data_root) / k / "index.csv").exists()])
        # frames whose reference mask is blank have a degenerate Dice (0 or 1): never pick them as examples
        diff_csv = Path(a.out) / "difficulty.csv"
        if diff_csv.exists():
            dd = pd.read_csv(diff_csv, dtype={"image_id": str})
            blank = set(zip(dd.loc[dd.area_frac <= 0, "subset"], dd.loc[dd.area_frac <= 0, "image_id"]))
        else:
            blank = set()
            for _, r in index[index.split == "test"].iterrows():
                if read_mask(r["mask"], r.mask_mode).sum() == 0:
                    blank.add((r.subset, Path(r.image).stem))
        w = w[[k not in blank for k in w.index]]
        print(f"[qualitative] {len(blank)} blank-mask frames excluded from the candidates")
        pick = list(w["gain"].nlargest(a.n // 2).index) + list(w["gain"].nsmallest(a.n - a.n // 2).index)
        grid(pick, cols, index, a.out, "figure4_qualitative")
    else:
        for ds in ("isic2018", "busi", "glas"):
            cols = [(lab, _find_run(a.results, f"p2_{ds}_mitb2_{dec}_s0")) for lab, dec in
                    (("U-Net", "unet"), ("FPN", "fpn"), ("All-MLP", "segformer"), ("PHD", "phd"))]
            cols = [(k, v) for k, v in cols if v is not None]
            if not cols:
                continue
            index = load_index(a.data_root, ds)
            te = index[index.split == "test"].sample(n=min(2, (index.split == "test").sum()), random_state=0)
            rows = [(r.subset, Path(r.image).stem) for _, r in te.iterrows()]
            grid(rows, cols, index, a.out, f"figure6_qualitative_{ds}")


if __name__ == "__main__":
    main()
