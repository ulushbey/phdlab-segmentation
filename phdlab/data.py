"""Dataset preparation (index CSVs) and PyTorch datasets.

Every dataset is converted into ONE index CSV with the columns
    image, mask, split, subset, group, source, mask_mode
so that training/evaluation code never depends on how a Kaggle/HF mirror names its folders.

split     : train | val | test
subset    : name of the test set (e.g. 'Kvasir', 'ETIS', 'GlaS-testA'); train/val rows use the
            dataset name
group     : duplicate group id (BUSI de-duplication); rows of one group never cross splits
mask_mode : gray | rgb_any | instance | union_gray (how to binarise the mask file)

Validation rows are ALWAYS taken from the training data (never from a test set), with a fixed
seed shared by every configuration and training seed.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
SPLIT_SEED = 2024
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

cv2.setNumThreads(1)


# --------------------------------------------------------------------------------------
# generic helpers
# --------------------------------------------------------------------------------------
def _is_img(p: str) -> bool:
    return p.lower().endswith(IMG_EXTS)


def _list_images(d) -> list[str]:
    d = str(d)
    return sorted(os.path.join(d, f) for f in os.listdir(d) if _is_img(f))


def _stem(p: str) -> str:
    return os.path.splitext(os.path.basename(p))[0]


def _walk_dirs(root):
    for dirpath, dirnames, _ in os.walk(root):
        for dn in dirnames:
            yield os.path.join(dirpath, dn)


def _img_mask_subdirs(d):
    """Return (images_dir, masks_dir) if d holds image/mask subfolders, else None."""
    subs = {s.lower(): os.path.join(d, s) for s in os.listdir(d) if os.path.isdir(os.path.join(d, s))}
    img = subs.get("images") or subs.get("image") or subs.get("imgs")
    msk = subs.get("masks") or subs.get("mask") or subs.get("gt") or subs.get("labels")
    if img and msk and _list_images(img) and _list_images(msk):
        return img, msk
    return None


def _pair(img_dir, mask_dir, mask_suffixes=("",)):
    masks = {}
    for m in _list_images(mask_dir):
        masks[_stem(m)] = m
    pairs, missing = [], 0
    for im in _list_images(img_dir):
        st = _stem(im)
        hit = None
        for suf in mask_suffixes:
            if st + suf in masks:
                hit = masks[st + suf]
                break
        if hit is None:
            missing += 1
            continue
        pairs.append((im, hit))
    if missing:
        print(f"  [warn] {missing} images in {img_dir} had no mask and were skipped")
    return pairs


def _write_index(rows, out_dir, key):
    out = Path(out_dir) / key
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=["image", "mask", "split", "subset", "group", "source", "mask_mode"])
    df.to_csv(out / "index.csv", index=False)
    print(f"  -> wrote {out / 'index.csv'}")
    print(df.groupby(["split", "subset"]).size().to_string())
    return df


def _split_ids(n, fracs, rng):
    """Split range(n) into consecutive chunks after a permutation; fracs sum to 1."""
    perm = rng.permutation(n)
    cuts = np.cumsum([int(round(f * n)) for f in fracs[:-1]])
    return np.split(perm, cuts)


# --------------------------------------------------------------------------------------
# Paper 1: polyp datasets
# --------------------------------------------------------------------------------------
POLYP_TESTS = {
    "Kvasir": ["kvasir", "test_kvasir", "kvasir-seg"],
    "CVC-ClinicDB": ["cvc-clinicdb", "test_cvc_clinicdb", "cvc-612", "clinicdb", "cvc_clinicdb"],
    "CVC-ColonDB": ["cvc-colondb", "test_cvc_colondb", "colondb", "cvc_colondb"],
    "ETIS": ["etis-laribpolypdb", "test_etis", "etis", "etis_laribpolypdb"],
    "CVC-300": ["cvc-300", "test_cvc300", "endoscene", "cvc-t", "cvc_300"],
}
POLYP_EXPECTED = {"train": 1450, "Kvasir": 100, "CVC-ClinicDB": 62, "CVC-ColonDB": 380, "ETIS": 196, "CVC-300": 60}


def prepare_polyp(src_root, out_dir, val_frac=0.10):
    """PraNet protocol (1,450 train images; five test sets). Works with the PraNet Google-Drive
    layout (TrainDataset/image,mask + TestDataset/<name>/images,masks) and with flat mirrors
    (train/images,masks + test_kvasir/images,masks, ...)."""
    print(f"[polyp] scanning {src_root}")
    train_dir, tests = None, {}
    for d in _walk_dirs(src_root):
        base = os.path.basename(d).lower()
        sub = None
        if base in ("traindataset", "train") and train_dir is None:
            sub = _img_mask_subdirs(d)
            if sub:
                train_dir = sub
                continue
        for name, aliases in POLYP_TESTS.items():
            if base in aliases and name not in tests:
                sub = _img_mask_subdirs(d)
                if sub:
                    tests[name] = sub
    if train_dir is None:
        raise FileNotFoundError("PraNet training folder (TrainDataset/ or train/ with images+masks) not found")
    rng = np.random.RandomState(SPLIT_SEED)
    pairs = _pair(*train_dir)
    # stratify the held-out validation set by source: CVC-ClinicDB frames have numeric names
    by_src = defaultdict(list)
    for p in pairs:
        by_src["CVC-ClinicDB" if _stem(p[0]).isdigit() else "Kvasir"].append(p)
    rows = []
    for src, plist in sorted(by_src.items()):
        val_idx = set(rng.permutation(len(plist))[: int(round(val_frac * len(plist)))].tolist())
        for i, (im, m) in enumerate(plist):
            rows.append([im, m, "val" if i in val_idx else "train", "polyp-train", -1, src, "gray"])
    for name in POLYP_TESTS:
        if name not in tests:
            print(f"  [warn] test set {name} not found")
            continue
        for im, m in _pair(*tests[name]):
            rows.append([im, m, "test", name, -1, name, "gray"])
    df = _write_index(rows, out_dir, "polyp")
    n_train = int((df.split != "test").sum())
    checks = {"train": n_train, **df[df.split == "test"].groupby("subset").size().to_dict()}
    for k, v in POLYP_EXPECTED.items():
        if checks.get(k) != v:
            print(f"  [warn] expected {v} images for {k}, found {checks.get(k)} - check the source folder")
    return df


def prepare_bkai(src_root, out_dir):
    """BKAI-IGH NeoPolyp-Small (1,000 annotated WLI images) used ONLY as an external test set.
    Masks are RGB (red = neoplastic, green = non-neoplastic) and are merged into one class."""
    print(f"[bkai] scanning {src_root}")
    gt_dir, img_dir = None, None
    for d in _walk_dirs(src_root):
        base = os.path.basename(d).lower()
        if base == "train_gt" and _list_images(d):
            gt_dir = d
        elif base == "train" and "train_gt" not in d.lower() and _list_images(d):
            img_dir = d
    if not (gt_dir and img_dir):
        raise FileNotFoundError("BKAI-IGH folders train/ and train_gt/ not found")
    rows = [[im, m, "test", "BKAI-IGH", -1, "BKAI-IGH", "rgb_any"] for im, m in _pair(img_dir, gt_dir)]
    return _write_index(rows, out_dir, "bkai")


def prepare_polypgen(src_root, out_dir):
    """PolypGen single-frame data, centres C1..C6 (sequence frames are excluded)."""
    print(f"[polypgen] scanning {src_root}")
    rows = []
    for d in _walk_dirs(src_root):
        base = os.path.basename(d)
        m = re.fullmatch(r"images_C([1-6])", base)
        if not m or "sequence" in d.lower():
            continue
        k = m.group(1)
        mdir = os.path.join(os.path.dirname(d), f"masks_C{k}")
        if not os.path.isdir(mdir):
            continue
        for im, mk in _pair(d, mdir, mask_suffixes=("_mask", "")):
            rows.append([im, mk, "test", f"PolypGen-C{k}", -1, f"PolypGen-C{k}", "gray"])
    if not rows:
        raise FileNotFoundError("PolypGen images_C*/masks_C* folders not found")
    return _write_index(rows, out_dir, "polypgen")


# --------------------------------------------------------------------------------------
# Paper 2: other modalities
# --------------------------------------------------------------------------------------
def _find_by_substring(root, needle):
    needle = needle.lower()
    hits = [d for d in _walk_dirs(root) if needle in os.path.basename(d).lower() and _list_images(d)]
    return sorted(hits, key=len)[0] if hits else None


def prepare_isic2018(src_root, out_dir):
    """ISIC 2018 Task 1. Official validation/test ground truth is used when present; otherwise the
    2,594 training images are split 70/10/20 with a fixed seed (reported in the paper)."""
    print(f"[isic2018] scanning {src_root}")
    tr_in = _find_by_substring(src_root, "training_input")
    tr_gt = _find_by_substring(src_root, "training_groundtruth")
    if not (tr_in and tr_gt):
        raise FileNotFoundError("ISIC2018_Task1-2_Training_Input / ISIC2018_Task1_Training_GroundTruth not found")
    va_in = _find_by_substring(src_root, "validation_input")
    va_gt = _find_by_substring(src_root, "validation_groundtruth")
    te_in = _find_by_substring(src_root, "test_input")
    te_gt = _find_by_substring(src_root, "test_groundtruth")
    rows = []
    train_pairs = _pair(tr_in, tr_gt, mask_suffixes=("_segmentation",))
    if va_in and va_gt and te_in and te_gt:
        print("  using the official ISIC 2018 validation and test splits")
        for im, m in train_pairs:
            rows.append([im, m, "train", "ISIC2018", -1, "ISIC2018", "gray"])
        for im, m in _pair(va_in, va_gt, mask_suffixes=("_segmentation",)):
            rows.append([im, m, "val", "ISIC2018", -1, "ISIC2018", "gray"])
        for im, m in _pair(te_in, te_gt, mask_suffixes=("_segmentation",)):
            rows.append([im, m, "test", "ISIC2018-test", -1, "ISIC2018", "gray"])
    else:
        print("  official val/test ground truth not found -> fixed-seed 70/10/20 split of training data")
        rng = np.random.RandomState(SPLIT_SEED)
        tr, va, te = _split_ids(len(train_pairs), (0.7, 0.1, 0.2), rng)
        lab = {**{int(i): "train" for i in tr}, **{int(i): "val" for i in va}, **{int(i): "test" for i in te}}
        for i, (im, m) in enumerate(train_pairs):
            sp = lab[i]
            rows.append([im, m, sp, "ISIC2018-test" if sp == "test" else "ISIC2018", -1, "ISIC2018", "gray"])
    return _write_index(rows, out_dir, "isic2018")


def _dhash(path, size=8):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    g = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).flatten()


def _duplicate_groups(paths, max_hamming=4):
    hashes = np.stack([_dhash(p) for p in paths])
    n = len(paths)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        d = (hashes[i + 1:] != hashes[i]).sum(1)
        for j in np.nonzero(d <= max_hamming)[0]:
            ra, rb = find(i), find(i + 1 + int(j))
            if ra != rb:
                parent[rb] = ra
    roots = [find(i) for i in range(n)]
    remap = {r: k for k, r in enumerate(sorted(set(roots)))}
    return np.array([remap[r] for r in roots])


def prepare_busi(src_root, out_dir, fracs=(0.7, 0.1, 0.2)):
    """BUSI benign + malignant images (normal images have empty masks and are excluded).
    Near-duplicate images (reported by Pawlowska et al., 2023) are grouped with a perceptual hash
    and every group is kept inside a single split to prevent train/test leakage."""
    print(f"[busi] scanning {src_root}")
    items = []
    for cls in ("benign", "malignant"):
        cands = [d for d in _walk_dirs(src_root) if os.path.basename(d).lower() == cls and _list_images(d)]
        if not cands:
            raise FileNotFoundError(f"BUSI folder '{cls}' not found")
        d = sorted(cands, key=len)[0]
        files = _list_images(d)
        imgs = [f for f in files if "_mask" not in _stem(f)]
        for im in imgs:
            st = _stem(im)
            masks = sorted(f for f in files if re.fullmatch(re.escape(st) + r"_mask(_\d+)?", _stem(f)))
            if masks:
                items.append((im, "|".join(masks), cls))
    groups = _duplicate_groups([it[0] for it in items])
    sizes = np.bincount(groups)
    print(f"  {len(items)} images, {int((sizes > 1).sum())} duplicate groups covering {int(sizes[sizes > 1].sum())} images")
    # group-aware, class-stratified split
    rng = np.random.RandomState(SPLIT_SEED)
    gid_cls = {}
    for (im, m, cls), g in zip(items, groups):
        gid_cls.setdefault(g, []).append(cls)
    group_label = {g: max(set(c), key=c.count) for g, c in gid_cls.items()}
    split_of_group = {}
    for cls in ("benign", "malignant"):
        gs = [g for g, c in group_label.items() if c == cls]
        gs = [gs[i] for i in rng.permutation(len(gs))]
        total = sum(sizes[g] for g in gs)
        targets = {"train": fracs[0] * total, "val": fracs[1] * total, "test": fracs[2] * total}
        filled = {"train": 0, "val": 0, "test": 0}
        for g in gs:
            sp = max(targets, key=lambda s: targets[s] - filled[s])
            split_of_group[g] = sp
            filled[sp] += sizes[g]
    rows = []
    for (im, m, cls), g in zip(items, groups):
        sp = split_of_group[g]
        rows.append([im, m, sp, "BUSI-test" if sp == "test" else "BUSI", int(g), cls, "union_gray"])
    return _write_index(rows, out_dir, "busi")


def prepare_glas(src_root, out_dir, val_frac=0.15):
    """GlaS (MICCAI 2015): 85 training images, test A (60) and test B (20)."""
    print(f"[glas] scanning {src_root}")
    files = {}
    for dirpath, _, fnames in os.walk(src_root):
        for f in fnames:
            if f.lower().endswith(".bmp"):
                files[os.path.splitext(f)[0]] = os.path.join(dirpath, f)
    rows_tr, rows = [], []
    for st, p in sorted(files.items()):
        m = re.fullmatch(r"(train|testA|testB)_(\d+)", st)
        if not m or f"{st}_anno" not in files:
            continue
        part = m.group(1)
        if part == "train":
            rows_tr.append((p, files[f"{st}_anno"]))
        else:
            rows.append([p, files[f"{st}_anno"], "test", f"GlaS-{part}", -1, f"GlaS-{part}", "instance"])
    if not rows_tr:
        raise FileNotFoundError("GlaS train_*.bmp / train_*_anno.bmp files not found")
    rng = np.random.RandomState(SPLIT_SEED)
    val_idx = set(rng.permutation(len(rows_tr))[: int(round(val_frac * len(rows_tr)))].tolist())
    for i, (p, m) in enumerate(rows_tr):
        rows.append([p, m, "val" if i in val_idx else "train", "GlaS", -1, "GlaS", "instance"])
    return _write_index(rows, out_dir, "glas")


PREPARERS = {
    "polyp": prepare_polyp,
    "bkai": prepare_bkai,
    "polypgen": prepare_polypgen,
    "isic2018": prepare_isic2018,
    "busi": prepare_busi,
    "glas": prepare_glas,
}


def load_index(data_root, key) -> pd.DataFrame:
    p = Path(data_root) / key / "index.csv"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing - run: python -m phdlab.data --dataset {key} --src <folder> --out {data_root}")
    return pd.read_csv(p)


# --------------------------------------------------------------------------------------
# loading / datasets
# --------------------------------------------------------------------------------------
def read_rgb(path) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(field: str, mode: str) -> np.ndarray:
    """Return a binary uint8 {0,1} mask."""
    out = None
    for p in str(field).split("|"):
        if mode == "rgb_any":
            a = cv2.imread(p, cv2.IMREAD_COLOR)
            b = (a[..., 2] > 127) | (a[..., 1] > 127)  # red (neoplastic) or green (non-neoplastic)
        else:
            a = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if a is None:
                raise IOError(f"cannot read {p}")
            b = a > 0 if mode == "instance" else a > 127
        out = b if out is None else (out | b)
    return out.astype(np.uint8)


def build_augment():
    import albumentations as A

    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02, p=0.5),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
    ])


def _to_tensor(img_u8: np.ndarray) -> torch.Tensor:
    x = (img_u8.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def _cache_dir() -> Path:
    """Session-local cache of decoded, resized training arrays (never part of the results)."""
    return Path(os.environ.get("PHDLAB_CACHE", os.path.join(tempfile.gettempdir(), "phdlab_cache")))


class TrainDataset(Dataset):
    """Resized images/masks are decoded once in the main process (threads) and shared with
    workers copy-on-write, so each epoch only costs augmentation. The decoded arrays are also
    cached on local disk, so later runs in the same session skip decoding (identical values)."""

    def __init__(self, df: pd.DataFrame, img_size: int, augment: bool, threads: int = 8):
        self.df = df.reset_index(drop=True)
        self.size = img_size
        self.aug = build_augment() if augment else None
        key = hashlib.sha1("\n".join(
            [f"{r.image}|{r['mask']}|{r.mask_mode}" for _, r in self.df.iterrows()] + [str(img_size)]
        ).encode()).hexdigest()[:20]
        fi, fm = _cache_dir() / f"{key}_img.npy", _cache_dir() / f"{key}_msk.npy"
        if not os.environ.get("PHDLAB_NO_CACHE") and fi.exists() and fm.exists():
            try:
                self.images, self.masks = np.load(fi), np.load(fm)
                if len(self.images) == len(self.df) == len(self.masks):
                    return
            except (OSError, ValueError):
                pass
        with ThreadPoolExecutor(max_workers=threads) as ex:
            items = list(ex.map(self._load, range(len(self.df))))
        self.images = np.stack([i[0] for i in items])
        self.masks = np.stack([i[1] for i in items])
        if not os.environ.get("PHDLAB_NO_CACHE"):
            try:  # write-then-rename, so a parallel run never reads a half-written file
                fi.parent.mkdir(parents=True, exist_ok=True)
                for arr, dst in ((self.images, fi), (self.masks, fm)):
                    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp.npy")
                    np.save(tmp, arr)
                    os.replace(tmp, dst)
            except OSError:
                pass

    def _load(self, i):
        r = self.df.iloc[i]
        img = cv2.resize(read_rgb(r.image), (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        m = read_mask(r["mask"], r.mask_mode) * 255
        m = cv2.resize(m, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        return img, m

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img, m = self.images[i], self.masks[i]
        if self.aug is not None:
            out = self.aug(image=img, mask=m)
            img, m = out["image"], out["mask"]
        return _to_tensor(img), torch.from_numpy((m > 127).astype(np.float32))[None]


class EvalDataset(Dataset):
    """Returns the resized network input together with the full-resolution binary mask
    (optionally capped so that the longer side is <= max_side)."""

    def __init__(self, df: pd.DataFrame, img_size: int, max_side: int = 1024):
        self.df = df.reset_index(drop=True)
        self.size = img_size
        self.max_side = max_side

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = read_rgb(r.image)
        m = read_mask(r["mask"], r.mask_mode)
        h, w = m.shape
        s = min(1.0, self.max_side / max(h, w))
        if s < 1.0:
            m = cv2.resize(m, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_NEAREST)
        x = _to_tensor(cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR))
        return x, torch.from_numpy(m.astype(np.uint8)), i


def main():
    ap = argparse.ArgumentParser(description="Build index CSVs for the experiments")
    ap.add_argument("--dataset", required=True, choices=sorted(PREPARERS))
    ap.add_argument("--src", required=True, help="folder that contains the downloaded dataset")
    ap.add_argument("--out", required=True, help="data root where <dataset>/index.csv is written")
    a = ap.parse_args()
    PREPARERS[a.dataset](a.src, a.out)


if __name__ == "__main__":
    main()
