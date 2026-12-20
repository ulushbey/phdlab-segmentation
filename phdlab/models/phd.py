"""Progressive Hierarchical Decoder (PHD) and PHDSeg, re-implemented from the published
description (Mirzamitdinov, Musaev, Youn, IEEE Access 14, 2026) with switches for the
component ablations of Paper 2.

Level k (k = 3, 2, 1):
    d_up = Up( phi_1x1(d_{k+1}) )          decoder-path projection   (proj_decoder)
    s_k  = phi_1x1(f_k)                     skip reduction            (proj_skip)
    d_k  = psi_3x3^n([d_up, s_k])           n = fusion_convs (default 2)
bridge : d_4 = phi_1x1(f_4)                                             (bridge)
ladder : decoder widths [D1..D4]; 'pow2' = [64,128,256,512] (default), 'enc' = encoder widths,
         'const128', 'const256'
head   : 'h4'   -> conv3x3-BN-ReLU, conv1x1 at H/4, bilinear x4 (default)
         'full' -> two extra upsampling stages to H/2 and H before the 1x1 classifier
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from segmentation_models_pytorch.encoders import get_encoder

from .frequency import FrequencyStack

LADDERS = {"pow2": (64, 128, 256, 512), "const128": (128,) * 4, "const256": (256,) * 4}


class ConvBNReLU(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int):
        super().__init__(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class _Level(nn.Module):
    def __init__(self, prev: int, ck: int, dk: int, proj_decoder: bool, proj_skip: bool, fusion_convs: int):
        super().__init__()
        self.proj = ConvBNReLU(prev, dk, 1) if proj_decoder else nn.Identity()
        self.skip = ConvBNReLU(ck, dk, 1) if proj_skip else nn.Identity()
        cin = (dk if proj_decoder else prev) + (dk if proj_skip else ck)
        layers = [ConvBNReLU(cin, dk, 3)] + [ConvBNReLU(dk, dk, 3) for _ in range(fusion_convs - 1)]
        self.fuse = nn.Sequential(*layers)

    def forward(self, d, f):
        d = self.proj(d)
        d = F.interpolate(d, size=f.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([d, self.skip(f)], 1))


class PHDDecoder(nn.Module):
    def __init__(self, enc_channels, ladder: str = "pow2", proj_decoder: bool = True, proj_skip: bool = True,
                 bridge: bool = True, fusion_convs: int = 2, head: str = "h4"):
        super().__init__()
        c1, c2, c3, c4 = enc_channels
        d1, d2, d3, d4 = tuple(enc_channels) if ladder == "enc" else LADDERS[ladder]
        self.bridge = ConvBNReLU(c4, d4, 1) if bridge else None
        prev = d4 if bridge else c4
        self.levels = nn.ModuleList()
        for ck, dk in ((c3, d3), (c2, d2), (c1, d1)):
            self.levels.append(_Level(prev, ck, dk, proj_decoder, proj_skip, fusion_convs))
            prev = dk
        if head == "h4":
            self.head = nn.Sequential(ConvBNReLU(d1, d1, 3), nn.Conv2d(d1, 1, 1))
        elif head == "full":
            a, b = max(d1 // 2, 16), max(d1 // 4, 16)
            up = lambda: nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.head = nn.Sequential(up(), ConvBNReLU(d1, a, 3), ConvBNReLU(a, a, 3),
                                      up(), ConvBNReLU(a, b, 3), ConvBNReLU(b, b, 3), nn.Conv2d(b, 1, 1))
        else:
            raise ValueError(head)

    def forward(self, feats, out_size):
        f1, f2, f3, f4 = feats
        d = self.bridge(f4) if self.bridge is not None else f4
        for lvl, f in zip(self.levels, (f3, f2, f1)):
            d = lvl(d, f)
        y = self.head(d)
        return F.interpolate(y, size=out_size, mode="bilinear", align_corners=False)


class PHDSeg(nn.Module):
    def __init__(self, encoder_name: str = "mit_b2", encoder_weights="imagenet", freq: str | None = None,
                 freq_tau: float = 0.25, **decoder_kwargs):
        super().__init__()
        self.encoder = get_encoder(encoder_name, in_channels=3, depth=5, weights=encoder_weights)
        enc_ch = list(self.encoder.out_channels[-4:])
        self.freq = FrequencyStack(freq, enc_ch, freq_tau) if freq and freq != "none" else None
        self.decoder = PHDDecoder(enc_ch, **decoder_kwargs)

    def forward(self, x):
        feats = self.encoder(x)[-4:]
        if self.freq is not None:
            feats = self.freq(feats)
        return self.decoder(feats, x.shape[-2:])

    def gate_stats(self):
        return self.freq.gate_stats() if self.freq is not None else {}
