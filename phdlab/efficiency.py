"""Parameters, multiply-accumulates (fvcore) and inference speed for every configuration.

    python -m phdlab.efficiency --paper 1 --out results/efficiency_p1.csv
    python -m phdlab.efficiency --paper 2 --out results/efficiency_p2.csv

FPS protocol: batch size 1, input already on the GPU, 50 warm-up iterations, 300 timed
iterations with torch.cuda.synchronize(); reported for FP32 and FP16 autocast. GMACs are
counted by fvcore (one multiply-add = one MAC) at the training resolution, with handles for broadcast
matrix products and fused attention, which fvcore's defaults undercount or skip.
"""
from __future__ import annotations

import argparse
import time

import pandas as pd
import torch

from .models import build_model
from .utils import count_params


def configs(paper: int, ext: bool = False):
    if paper == 1:
        out = [dict(encoder="mit_b2", decoder="phd", freq=f) for f in
               ("none", "ffe", "shg", "se", "fca", "afg_c", "afg_s", "afg_cs", "afg_cs_u")]
        out += [dict(encoder="tu-pvt_v2_b2", decoder="phd", freq=f) for f in ("none", "afg_cs")]
        return out, 352
    decoders = ("emcad", "gcascade") if ext else ("unet", "fpn", "segformer", "phd")
    out = [dict(encoder=e, decoder=d, freq="none") for e in ("resnet50", "mit_b2", "tu-pvt_v2_b2") for d in decoders]
    return out, 256


def _matmul_macs(inputs, outputs):
    """Every output element of a (broadcast) matrix product costs K multiply-adds.
    fvcore's default handle drops broadcast batch dimensions, e.g. the C dimension of A_H @ F."""
    from fvcore.nn.jit_handles import get_shape
    a, out = get_shape(inputs[0]), get_shape(outputs[0])
    n = 1
    for d in out:
        n *= d
    return n * a[-1]


def _sdpa_macs(inputs, outputs):
    """scaled_dot_product_attention (skipped by fvcore): Q K^T plus attention times V."""
    from fvcore.nn.jit_handles import get_shape
    q, k, out = get_shape(inputs[0]), get_shape(inputs[1]), get_shape(outputs[0])
    lead = 1
    for d in q[:-1]:
        lead *= d
    o = 1
    for d in out:
        o *= d
    return lead * k[-2] * q[-1] + o * k[-2]


def gmacs(model, size):
    from fvcore.nn import FlopCountAnalysis
    x = torch.randn(1, 3, size, size)
    fca = FlopCountAnalysis(model.eval().cpu(), x)
    fca.set_op_handle("aten::matmul", _matmul_macs, "aten::scaled_dot_product_attention", _sdpa_macs)
    fca.unsupported_ops_warnings(False)
    fca.uncalled_modules_warnings(False)
    return fca.total() / 1e9


@torch.no_grad()
def fps(model, size, half: bool, warm=50, iters=300):
    dev = torch.device("cuda")
    model = model.eval().to(dev)
    x = torch.randn(1, 3, size, size, device=dev)
    with torch.autocast("cuda", dtype=torch.float16, enabled=half):
        for _ in range(warm):
            model(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        for _ in range(iters):
            model(x)
        torch.cuda.synchronize()
    return iters / (time.perf_counter() - t), torch.cuda.max_memory_allocated() / 2**20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", type=int, required=True, choices=(1, 2))
    ap.add_argument("--out", required=True)
    ap.add_argument("--ext", action="store_true", help="Paper 2: only the EMCAD and G-CASCADE pairs")
    a = ap.parse_args()
    cfgs, size = configs(a.paper, a.ext)
    rows = []
    for c in cfgs:
        m = build_model(c["encoder"], c["decoder"], weights=None, freq=c["freq"], img_size=size)
        n, ne = count_params(m), count_params(m.encoder)
        row = {**c, "img_size": size, "params_M": n / 1e6, "decoder_params_M": (n - ne) / 1e6, "GMACs": gmacs(m, size)}
        if torch.cuda.is_available():
            row["fps_fp32"], row["mem_fp32_MB"] = fps(m, size, False)
            row["fps_fp16"], row["mem_fp16_MB"] = fps(m, size, True)
            row["gpu"] = torch.cuda.get_device_name(0)
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
