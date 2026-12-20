"""End-to-end smoke test on synthetic data (CPU, a few minutes).

Builds fake datasets in every supported folder layout, prepares the index CSVs, trains tiny
models for both papers (2 epochs, 64 x 64, random init), and runs both analysis pipelines.
It checks that the code runs; the numbers it produces are meaningless.

    python -m tests.smoke_test --tmp /tmp/phdlab_smoke [--phase data|p1|p2|analysis|all]
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np


def _sample(rng, size=(96, 128)):
    h, w = size
    img = (rng.normal(120, 25, (h, w, 3))).clip(0, 255).astype(np.uint8)
    m = np.zeros((h, w), np.uint8)
    c = (int(rng.integers(w // 4, 3 * w // 4)), int(rng.integers(h // 4, 3 * h // 4)))
    ax = (int(rng.integers(8, w // 4)), int(rng.integers(8, h // 4)))
    cv2.ellipse(m, c, ax, float(rng.integers(0, 180)), 0, 360, 1, -1)
    img[m > 0] = (img[m > 0] * 0.6 + np.array([200, 90, 90]) * 0.4).astype(np.uint8)
    return img, m


def _save(img, m, ip, mp, mask_rgb=False, scale=255):
    ip.parent.mkdir(parents=True, exist_ok=True)
    mp.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ip), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if mask_rgb:
        rgb = np.zeros(m.shape + (3,), np.uint8)
        rgb[m > 0] = (0, 0, 255)  # BGR red
        cv2.imwrite(str(mp), rgb)
    else:
        cv2.imwrite(str(mp), (m * scale).astype(np.uint8))


def build_fake_sources(root: Path, seed=0):
    rng = np.random.default_rng(seed)
    src = root / "src"
    if src.exists():
        shutil.rmtree(src)
    # PraNet layout
    for i in range(24):
        name = f"{i + 1}.png" if i % 3 == 0 else f"cju{i:05d}abc.png"
        img, m = _sample(rng)
        _save(img, m, src / "pranet/TrainDataset/image" / name, src / "pranet/TrainDataset/mask" / name)
    for t in ("Kvasir", "CVC-ClinicDB", "CVC-ColonDB", "ETIS-LaribPolypDB", "CVC-300"):
        for i in range(8):
            img, m = _sample(rng)
            _save(img, m, src / f"pranet/TestDataset/{t}/images/{i}.png", src / f"pranet/TestDataset/{t}/masks/{i}.png")
    # BKAI
    for i in range(8):
        img, m = _sample(rng)
        _save(img, m, src / f"bkai/train/train/b{i}.jpeg", src / f"bkai/train_gt/train_gt/b{i}.jpeg", mask_rgb=True)
    # PolypGen
    for k in (1, 2):
        for i in range(6):
            img, m = _sample(rng)
            _save(img, m, src / f"polypgen/data_C{k}/images_C{k}/c{k}_{i}.jpg", src / f"polypgen/data_C{k}/masks_C{k}/c{k}_{i}_mask.jpg")
    # ISIC 2018 (training data only -> fixed-seed split)
    for i in range(30):
        img, m = _sample(rng)
        _save(img, m, src / f"isic/ISIC2018_Task1-2_Training_Input/ISIC_{i:07d}.jpg",
              src / f"isic/ISIC2018_Task1_Training_GroundTruth/ISIC_{i:07d}_segmentation.png")
    # BUSI with duplicates and multi-masks
    for cls in ("benign", "malignant", "normal"):
        for i in range(1, 16):
            img, m = _sample(rng)
            d = src / f"busi/Dataset_BUSI_with_GT/{cls}"
            _save(img, m, d / f"{cls} ({i}).png", d / f"{cls} ({i})_mask.png")
            if i == 3:
                _save(img, m, d / f"{cls} ({i}).png", d / f"{cls} ({i})_mask_1.png")
            if i in (5, 6):  # exact duplicate of image 4
                shutil.copy(d / f"{cls} (4).png", d / f"{cls} ({i}).png")
    # GlaS (instance masks)
    for part, n in (("train", 20), ("testA", 8), ("testB", 6)):
        for i in range(1, n + 1):
            img, m = _sample(rng)
            _save(img, m, src / f"glas/{part}_{i}.bmp", src / f"glas/{part}_{i}_anno.bmp", scale=7)
    return src


def phase_data(root):
    from phdlab import data
    src = build_fake_sources(root)
    out = root / "data"
    data.prepare_polyp(src / "pranet", out)
    data.prepare_bkai(src / "bkai", out)
    data.prepare_polypgen(src / "polypgen", out)
    data.prepare_isic2018(src / "isic", out)
    df = data.prepare_busi(src / "busi", out)
    # duplicates must never cross splits
    assert df.groupby("group").split.nunique().max() == 1, "duplicate group crosses splits"
    data.prepare_glas(src / "glas", out)


def _train(root, extra):
    from phdlab import train
    base = ["--data-root", str(root / "data"), "--out-root", str(root / "results"), "--img-size", "64", "--epochs", "2",
            "--patience", "5", "--batch-size", "4", "--workers", "0", "--metric-procs", "1", "--weights", "none"]
    train.main(base + extra)


def phase_p1(root):
    for s in (0, 1):
        for f in ("none", "ffe", "shg", "se", "fca", "afg_cs", "afg_c", "afg_s", "afg_cs_u"):
            _train(root, ["--paper", "1", "--dataset", "polyp", "--extra-test", "bkai,polypgen", "--encoder", "mit_b2",
                          "--decoder", "phd", "--freq", f, "--seed", str(s)] + (["--save-preds"] if s == 0 else []))
        _train(root, ["--paper", "1", "--dataset", "polyp", "--extra-test", "bkai,polypgen", "--encoder", "mit_b2",
                      "--decoder", "phd", "--freq", "afg_cs", "--tau", "0.5", "--seed", str(s)])
        for f in ("none", "afg_cs"):
            _train(root, ["--paper", "1", "--dataset", "polyp", "--extra-test", "bkai", "--encoder", "tu-pvt_v2_b2",
                          "--decoder", "phd", "--freq", f, "--seed", str(s)])


def phase_p2(root):
    for s in (0, 1):
        for ds in ("busi", "glas"):
            for e in ("resnet50", "mit_b2"):
                for d in ("unet", "fpn", "segformer", "phd"):
                    _train(root, ["--paper", "2", "--dataset", ds, "--encoder", e, "--decoder", d, "--seed", str(s),
                                  "--sod", "none", "--surface"] + (["--save-preds"] if s == 0 else []))
            for abl in (["--no-dec-proj"], ["--ladder", "enc"], ["--head", "full"]):
                _train(root, ["--paper", "2", "--dataset", ds, "--encoder", "mit_b2", "--decoder", "phd", "--seed", str(s),
                              "--sod", "none", "--surface"] + abl)
    _train(root, ["--paper", "2", "--dataset", "isic2018", "--encoder", "mit_b2", "--decoder", "upernet", "--seed", "0",
                  "--sod", "none", "--surface"])


def phase_analysis(root):
    from analysis import paper1_stats, paper2_stats, qualitative
    import sys
    r, d = str(root / "results"), str(root / "data")
    sys.argv = ["x", "--results", r, "--data-root", d, "--out", str(root / "analysis_p1")]
    paper1_stats.main()
    sys.argv = ["x", "--results", r, "--out", str(root / "analysis_p2")]
    paper2_stats.main()
    sys.argv = ["x", "--paper", "1", "--results", r, "--data-root", d, "--out", str(root / "analysis_p1"), "--n", "2"]
    qualitative.main()
    sys.argv = ["x", "--paper", "2", "--results", r, "--data-root", d, "--out", str(root / "analysis_p2")]
    qualitative.main()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", default="/tmp/phdlab_smoke")
    ap.add_argument("--phase", default="all", choices=("data", "p1", "p2", "analysis", "all"))
    a = ap.parse_args()
    root = Path(a.tmp)
    root.mkdir(parents=True, exist_ok=True)
    for ph, fn in (("data", phase_data), ("p1", phase_p1), ("p2", phase_p2), ("analysis", phase_analysis)):
        if a.phase in (ph, "all"):
            print(f"===== phase {ph} =====")
            fn(root)
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
