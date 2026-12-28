"""CPU check of the EMCAD and G-CASCADE wrappers (needs the official repositories, see phdlab/models/external.py).

    PHDLAB_EXTERNAL=/path/to/external python -m tests.test_external
"""
import time

import torch

from phdlab.losses import structure_loss
from phdlab.models import build_model
from phdlab.models.external import multi_output_loss
from phdlab.utils import count_params


def check(encoder, decoder, size=256):
    torch.manual_seed(0)
    x = torch.randn(2, 3, size, size)
    y = (torch.rand(2, 1, size, size) > 0.7).float()
    t0 = time.time()
    m = build_model(encoder, decoder, weights=None, img_size=size)
    m.train()
    out = m(x)
    assert out.shape == (2, 1, size, size), out.shape
    structure_loss(out, y).backward()
    m.eval()
    with torch.no_grad():
        assert m(x[:1]).shape == (1, 1, size, size)
    md = build_model(encoder, decoder, weights=None, img_size=size, deep_supervision=True)
    md.train()
    maps = md(x)
    assert isinstance(maps, list) and len(maps) == 4 and all(p.shape == (2, 1, size, size) for p in maps)
    loss = multi_output_loss(maps, y, decoder, structure_loss)
    loss.backward()
    md.eval()
    with torch.no_grad():
        assert md(x[:1]).shape == (1, 1, size, size)  # one aggregated map at test time
    n, ne = count_params(m), count_params(m.encoder)
    print(f"{encoder:>14} {decoder:>9}: total {n / 1e6:6.2f} M, decoder {(n - ne) / 1e6:6.2f} M, "
          f"ds-loss {float(loss):.3f}  ({time.time() - t0:.1f} s)", flush=True)
    return (n - ne) / 1e6


if __name__ == "__main__":
    for enc in ("mit_b2", "tu-pvt_v2_b2", "resnet50"):
        for dec in ("emcad", "gcascade"):
            check(enc, dec)
    print("external decoders OK")
