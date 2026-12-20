"""Frequency-domain feature modules applied to the four encoder stages (Paper 1).

Notation (one encoder stage, feature F in R^{C x H x W}):
    D   = A_H F A_W^T                      orthonormal 2-D DCT-II
    M_t = 1[ sqrt((u/H)^2 + (v/W)^2) <= t ]  low-pass mask with normalised cut-off t (tau)
    F_L = A_H^T (M_t * D) A_W,  F_H = F - F_L

Modules
    ffe      re-implemented FFE (static, amplify only): F' = F + sigmoid(gamma - 4) * F_H, gamma in R^C
             (zero-init; 1,024 parameters for MiT-B2). The original FFE code of the PHDSeg paper is not
             available; this follows its published description: DCT-based filtering at every encoder
             stage that amplifies the high-frequency content, with 1,024 parameters.
    shg      static signed gain:             F' = F + gamma * F_H,  gamma in R^C (zero-init)
    afg_c    adaptive channel gate:          F' = F + tanh(a_c(x)) * F_H
    afg_s    adaptive spatial gate:          F' = F + tanh(a_s(x)) * F_H
    afg_cs   adaptive channel+spatial gate:  F' = F + tanh(a_c(x) + a_s(x)) * F_H   (primary)
    afg_cs_u unsigned variant (amplify only): F' = F + sigmoid(a_c + a_s - 4) * F_H
    afg_cs_full no-split control:          F' = F + tanh(a_c(x) + a_s(x)) * F   (same branches and zero init as
             afg_cs, but gating the whole feature; its inputs use |F| instead of |F_H| and |F_L|; added in revision)
    se       squeeze-and-excitation control (no frequency decomposition), parameter-matched
    fca      FcaNet multi-spectral channel attention (top-16 DCT components), parameter-matched

Every adaptive gate starts as the identity mapping (zero-initialised last layers), so the
pre-trained encoder features are untouched at step 0. The signed gate (tanh) can either
amplify (g>0) or attenuate (g<0) the high-frequency component; this bidirectionality is one
of the hypotheses tested in the paper.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

FREQ_KINDS = ("none", "ffe", "shg", "afg_c", "afg_s", "afg_cs", "afg_cs_u", "se", "fca", "afg_cs_full")


def dct_matrix(n: int, device=None, dtype=torch.float32) -> torch.Tensor:
    k = torch.arange(n, device=device, dtype=dtype)[:, None]
    i = torch.arange(n, device=device, dtype=dtype)[None, :]
    a = torch.cos(math.pi * (2 * i + 1) * k / (2 * n)) * math.sqrt(2.0 / n)
    a[0] = a[0] / math.sqrt(2.0)
    return a


class DCTSplit(nn.Module):
    """Split a feature map into low- and high-frequency parts with an ideal DCT low-pass mask.
    Computed in float32 even under autocast."""

    def __init__(self, tau: float = 0.25):
        super().__init__()
        self.tau = float(tau)
        self._cache = {}

    def _mats(self, h, w, device):
        key = (h, w, device)
        if key not in self._cache:
            ah, aw = dct_matrix(h, device), dct_matrix(w, device)
            u = torch.arange(h, device=device, dtype=torch.float32)[:, None] / h
            v = torch.arange(w, device=device, dtype=torch.float32)[None, :] / w
            mask = ((u ** 2 + v ** 2).sqrt() <= self.tau).float()
            self._cache[key] = (ah, aw, mask)
        return self._cache[key]

    def forward(self, x: torch.Tensor):
        dtype = x.dtype
        x32 = x.float()
        ah, aw, mask = self._mats(x.shape[-2], x.shape[-1], x.device)
        with torch.autocast(device_type=x.device.type, enabled=False):
            d = ah @ x32 @ aw.t()
            low = ah.t() @ (d * mask) @ aw
        high = x32 - low
        return low.to(dtype), high.to(dtype)


class StaticHFGain(nn.Module):
    """One learnable gain per channel, the same for every image. signed=True: g = gamma (can amplify or
    attenuate); signed=False: g = sigmoid(gamma - 4) in (0, 1), amplification only (re-implemented FFE)."""

    def __init__(self, c: int, tau: float, signed: bool = True):
        super().__init__()
        self.split = DCTSplit(tau)
        self.signed = signed
        self.gamma = nn.Parameter(torch.zeros(c))
        self.last_stats = None

    def forward(self, x):
        _, high = self.split(x)
        g = (self.gamma if self.signed else torch.sigmoid(self.gamma - 4.0)).view(1, -1, 1, 1)
        self.last_stats = {"g_mean": g.mean().expand(x.shape[0]).detach(), "g_abs": g.abs().mean().expand(x.shape[0]).detach()}
        return x + g * high


class AdaptiveFrequencyGate(nn.Module):
    """AFG. mode in {'c','s','cs'}; signed=True uses tanh (bidirectional), False uses a shifted
    sigmoid (amplification only)."""

    def __init__(self, c: int, tau: float, mode: str = "cs", signed: bool = True, reduction: int = 8, full: bool = False):
        super().__init__()
        assert mode in ("c", "s", "cs")
        self.mode, self.signed, self.full = mode, signed, full
        self.split = DCTSplit(tau)
        if "c" in mode:
            hidden = max(c // reduction, 16)
            self.fc1 = nn.Linear(3 * c, hidden)
            self.fc2 = nn.Linear(hidden, c)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)
        if "s" in mode:
            self.sp1 = nn.Conv2d(4, 8, 3, padding=1)
            self.sp2 = nn.Conv2d(8, 1, 3, padding=1)
            nn.init.zeros_(self.sp2.weight)
            nn.init.zeros_(self.sp2.bias)
        self.last_stats = None

    def forward(self, x):
        if self.full:  # no-split control: the gate sees and scales the whole feature
            high, third = x, x.abs().amax((2, 3))
        else:
            low, high = self.split(x)
            third = low.abs().mean((2, 3))
        a = 0.0
        if "c" in self.mode:
            s = torch.cat([x.mean((2, 3)), high.abs().mean((2, 3)), third], 1)
            a = a + self.fc2(F.relu(self.fc1(s)))[:, :, None, None]
        if "s" in self.mode:
            z = torch.cat([high.abs().mean(1, keepdim=True), high.abs().amax(1, keepdim=True),
                           x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
            a = a + self.sp2(F.relu(self.sp1(z)))
        g = torch.tanh(a) if self.signed else torch.sigmoid(a - 4.0)
        self.last_stats = {"g_mean": g.float().mean(dim=tuple(range(1, g.dim()))).detach(),
                           "g_abs": g.float().abs().mean(dim=tuple(range(1, g.dim()))).detach()}
        return x + g * high


class SEGate(nn.Module):
    """Squeeze-and-excitation (Hu et al.) - capacity/attention control without frequency split."""

    def __init__(self, c: int, reduction: int = 16):
        super().__init__()
        h = max(c // reduction, 4)
        self.fc = nn.Sequential(nn.Linear(c, h, bias=False), nn.ReLU(inplace=True), nn.Linear(h, c, bias=False), nn.Sigmoid())
        self.last_stats = None

    def forward(self, x):
        w = self.fc(x.mean((2, 3)))
        return x * w[:, :, None, None]


# FcaNet "top16" frequency indices on a 7x7 DCT grid (Qin et al., ICCV 2021)
_TOP16_X = [0, 0, 6, 0, 0, 1, 1, 4, 5, 1, 3, 0, 0, 0, 3, 2]
_TOP16_Y = [0, 1, 0, 5, 2, 0, 2, 0, 0, 6, 0, 4, 6, 3, 5, 2]


def _fca_filter(pos, freq, n):
    r = math.cos(math.pi * freq * (pos + 0.5) / n) / math.sqrt(n)
    return r if freq == 0 else r * math.sqrt(2)


class FCAGate(nn.Module):
    """Multi-spectral channel attention (FcaNet) with the top-16 DCT components."""

    def __init__(self, c: int, dct_hw: int = 7, reduction: int = 16):
        super().__init__()
        assert c % len(_TOP16_X) == 0, "channels must be divisible by 16"
        self.hw = dct_hw
        part = c // len(_TOP16_X)
        w = torch.zeros(c, dct_hw, dct_hw)
        for i, (u, v) in enumerate(zip(_TOP16_X, _TOP16_Y)):
            u, v = u * (dct_hw // 7), v * (dct_hw // 7)
            for tx in range(dct_hw):
                for ty in range(dct_hw):
                    w[i * part:(i + 1) * part, tx, ty] = _fca_filter(tx, u, dct_hw) * _fca_filter(ty, v, dct_hw)
        self.register_buffer("weight", w)
        h = max(c // reduction, 4)
        self.fc = nn.Sequential(nn.Linear(c, h, bias=False), nn.ReLU(inplace=True), nn.Linear(h, c, bias=False), nn.Sigmoid())
        self.last_stats = None

    def forward(self, x):
        y = x
        if x.shape[-2:] != (self.hw, self.hw):
            y = F.adaptive_avg_pool2d(x, (self.hw, self.hw))
        y = (y * self.weight).sum((2, 3))
        return x * self.fc(y)[:, :, None, None]


def build_freq_module(kind: str, c: int, tau: float) -> nn.Module:
    if kind == "ffe":
        return StaticHFGain(c, tau, signed=False)
    if kind == "shg":
        return StaticHFGain(c, tau, signed=True)
    if kind == "afg_c":
        return AdaptiveFrequencyGate(c, tau, "c", True)
    if kind == "afg_s":
        return AdaptiveFrequencyGate(c, tau, "s", True)
    if kind == "afg_cs":
        return AdaptiveFrequencyGate(c, tau, "cs", True)
    if kind == "afg_cs_u":
        return AdaptiveFrequencyGate(c, tau, "cs", False)
    if kind == "afg_cs_full":
        return AdaptiveFrequencyGate(c, tau, "cs", True, full=True)
    if kind == "se":  # reduction 4 -> parameter count matched to afg_c (~0.19 M over 4 stages)
        return SEGate(c, reduction=4)
    if kind == "fca":
        return FCAGate(c, reduction=4)
    raise ValueError(f"unknown frequency module '{kind}'")


class FrequencyStack(nn.Module):
    """One module per encoder stage (strides 4, 8, 16, 32)."""

    def __init__(self, kind: str, channels, tau: float = 0.25):
        super().__init__()
        self.kind = kind
        self.mods = nn.ModuleList([build_freq_module(kind, c, tau) for c in channels])

    def forward(self, feats):
        return [m(f) for m, f in zip(self.mods, feats)]

    def gate_stats(self):
        out = {}
        for k, m in enumerate(self.mods, 1):
            st = getattr(m, "last_stats", None)
            if st:
                out[f"g_mean_s{k}"] = st["g_mean"]
                out[f"g_abs_s{k}"] = st["g_abs"]
        return out
