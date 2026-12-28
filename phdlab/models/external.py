"""EMCAD (Rahman, Munir and Marculescu, CVPR 2024) and G-CASCADE (Rahman and Marculescu, WACV 2024),
used unchanged from the authors' official repositories and attached to the encoders of this package.

The decoder code is not part of this package. It is released under the UT Austin Research License, which
does not allow redistribution, so each copy has to be obtained from the authors. Clone the two repositories
at the commits below (the Kaggle notebook does this) and set PHDLAB_EXTERNAL to the folder that holds them:

    git clone https://github.com/SLDGroup/EMCAD     "$PHDLAB_EXTERNAL/EMCAD"
    git -C "$PHDLAB_EXTERNAL/EMCAD" checkout 26c9c31f731f749b62c5fe83f44376dac75f3aa8
    git clone https://github.com/SLDGroup/G-CASCADE "$PHDLAB_EXTERNAL/G-CASCADE"
    git -C "$PHDLAB_EXTERNAL/G-CASCADE" checkout 08d76880027bfe14ed79def1eea3d8a4957fbab6

This module adds only what the official network classes add around their decoders: the encoder (here from
segmentation_models_pytorch, as for every other decoder in this study), one 1x1 prediction head per decoder
stage, and the output rule of the official test scripts (EMCAD: the finest-stage map; G-CASCADE: the sum of
the four stage maps). The decoder hyper-parameters are those of the official networks (EMCADNet and
PVT_GCASCADE in lib/networks.py). With deep_supervision=True the model returns the four stage maps in
training mode, and phdlab.train applies the loss of the official training scripts (multi_output_loss).
"""
from __future__ import annotations

import importlib
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from segmentation_models_pytorch.encoders import get_encoder

EXTERNAL = {
    # decoder: (folder, repository, commit, class in lib/decoders.py)
    "emcad": ("EMCAD", "https://github.com/SLDGroup/EMCAD", "26c9c31f731f749b62c5fe83f44376dac75f3aa8", "EMCAD"),
    "gcascade": ("G-CASCADE", "https://github.com/SLDGroup/G-CASCADE", "08d76880027bfe14ed79def1eea3d8a4957fbab6",
                 "GCASCADE"),
}


def external_root() -> Path:
    return Path(os.environ.get("PHDLAB_EXTERNAL", "external"))


def decoder_class(kind: str):
    """Import the decoder class from the official repository. Both repositories name their package 'lib', so any
    previously imported 'lib' is dropped first; one training process only ever needs one of them."""
    folder, url, commit, cls = EXTERNAL[kind]
    root = external_root() / folder
    if not (root / "lib" / "decoders.py").exists():
        raise FileNotFoundError(f"{kind}: clone {url} (commit {commit[:8]}) into {root}, or set PHDLAB_EXTERNAL")
    if not hasattr(np, "float"):
        # the official G-CASCADE code (gcn_lib/pos_embed.py) uses np.float, an alias removed in NumPy 1.24;
        # restoring the alias in this process keeps the authors' files unchanged
        np.float = float
    for name in [m for m in sys.modules if m == "lib" or m.startswith("lib.")]:
        del sys.modules[name]
    sys.path.insert(0, str(root))
    try:
        module = importlib.import_module("lib.decoders")
    finally:
        sys.path.remove(str(root))
    return getattr(module, cls)


class ExternalDecoderSeg(nn.Module):
    def __init__(self, encoder_name: str = "mit_b2", encoder_weights="imagenet", decoder: str = "emcad",
                 img_size: int = 256, deep_supervision: bool = False):
        super().__init__()
        if decoder not in EXTERNAL:
            raise ValueError(decoder)
        self.encoder = get_encoder(encoder_name, in_channels=3, depth=5, weights=encoder_weights)
        c1, c2, c3, c4 = list(self.encoder.out_channels[-4:])
        channels = [c4, c3, c2, c1]  # deepest first, as the official decoders expect
        dec = decoder_class(decoder)
        if decoder == "emcad":  # defaults of the official EMCADNet
            self.decoder = dec(channels=channels, kernel_sizes=[1, 3, 5], expansion_factor=2, dw_parallel=True,
                               add=True, lgag_ks=3, activation="relu")
        else:  # defaults of the official PVT_GCASCADE (additive skip aggregation); graph size follows the input size
            self.decoder = dec(channels=channels, img_size=img_size, k=11, padding=5, conv="mr", gcb_act="gelu",
                               activation="relu")
        self.heads = nn.ModuleList(nn.Conv2d(c, 1, 1) for c in channels)
        self.kind = decoder
        self.deep_supervision = deep_supervision

    def forward(self, x):
        f1, f2, f3, f4 = self.encoder(x)[-4:]
        outs = self.decoder(f4, [f3, f2, f1])  # stage maps from the deepest to the finest
        maps = [F.interpolate(h(o), size=x.shape[-2:], mode="bilinear", align_corners=False)
                for h, o in zip(self.heads, outs)]
        if self.training and self.deep_supervision:
            return maps
        if self.kind == "emcad":
            return maps[-1]
        return maps[0] + maps[1] + maps[2] + maps[3]


def multi_output_loss(maps, target, kind: str, loss_fn):
    """Losses of the official training scripts.
    EMCAD (train_polyp.py): every stage map and the sum of all four, weights 1.
    G-CASCADE (train_*.py, 'MUTATION'): the sum of every non-empty subset of the four stage maps."""
    if kind == "emcad":
        return sum(loss_fn(m, target) for m in maps) + loss_fn(sum(maps), target)
    total = 0.0
    for r in range(1, len(maps) + 1):
        for subset in combinations(maps, r):
            total = total + loss_fn(sum(subset), target)
    return total
