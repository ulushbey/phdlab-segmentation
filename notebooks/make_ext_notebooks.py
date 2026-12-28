# Generates the two extension notebooks (phdlab_p2_ext_chunk0/1.ipynb). It expects phdlab_ext_code.zip, a zip of
# phdlab/, analysis/, tests/ and requirements.txt of this repository, next to this file, and embeds it as base64.
"""Two self-contained Kaggle notebooks for the EMCAD / G-CASCADE extension of Paper 2 (chunk 0 and chunk 1).
The updated phdlab code is embedded as a base64 zip, so no new version of the phdlab-code dataset is needed."""
import base64
import json
from pathlib import Path

HERE = Path(__file__).parent
CODE_B64 = base64.b64encode((HERE / "phdlab_ext_code.zip").read_bytes()).decode()


def nb(cells):
    out = []
    for kind, src in cells:
        c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
        if kind == "code":
            c.update({"execution_count": None, "outputs": []})
        out.append(c)
    return {"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def cells(chunk):
    return [
        ("markdown", f'''
# Paper 2 extension - EMCAD and G-CASCADE decoders (chunk {chunk} of 2)

Same factorial design and recipe as the 150 Paper 2 runs: 3 encoders x 2 new decoders x 3 datasets x 3 seeds
(54 runs), then 18 runs of both decoders with the multi-output loss of their official training scripts on PVTv2-B2.
The decoders are used unchanged from the authors' repositories (cloned below at fixed commits, UT Austin Research
License, not redistributed).

**Settings:** Accelerator = *GPU T4 x2*, Internet = *On*. **Inputs:** ISIC 2018 Task 1, BUSI, GlaS (as in Paper 2).
'''),
        ("code", f'''
CHUNK = {chunk}          # this notebook runs chunk {chunk} of 2
N_CHUNKS = 2
PARALLEL = 2
BUDGET_H = 11.0    # no new run is started if it would end after this many hours (Kaggle stops at 12 h)
'''),
        ("code", r'''
import os, sys, subprocess, shutil, glob, base64, io, zipfile
os.chdir("/kaggle/working")
CODE_B64 = "''' + CODE_B64 + r'''"
if os.path.exists("phdlab_repo"):
    shutil.rmtree("phdlab_repo")
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_B64))).extractall("phdlab_repo")
os.chdir("/kaggle/working/phdlab_repo")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch==0.6.0",
                "pysodmetrics", "fvcore", "scikit-posthocs"], check=True)
EXT = "/kaggle/working/external"
os.makedirs(EXT, exist_ok=True)
for folder, url, commit in (("EMCAD", "https://github.com/SLDGroup/EMCAD", "26c9c31f731f749b62c5fe83f44376dac75f3aa8"),
                            ("G-CASCADE", "https://github.com/SLDGroup/G-CASCADE", "08d76880027bfe14ed79def1eea3d8a4957fbab6")):
    dst = os.path.join(EXT, folder)
    if not os.path.exists(dst):
        subprocess.run(["git", "clone", "-q", url, dst], check=True)
    subprocess.run(["git", "-C", dst, "checkout", "-q", commit], check=True)
    print(folder, subprocess.run(["git", "-C", dst, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
os.environ["PHDLAB_EXTERNAL"] = EXT
import torch, timm, numpy
print(torch.__version__, timm.__version__, numpy.__version__, torch.cuda.device_count(), "GPU(s)")
'''),
        ("code", r'''
DATA = "/kaggle/working/data"
def find(pattern):
    hits = glob.glob(pattern, recursive=True)
    return min(hits, key=len) if hits else None

isic = find("/kaggle/input/**/*Training_Input*")
busi = find("/kaggle/input/**/benign")
glas = find("/kaggle/input/**/train_1_anno.bmp")
print(isic, busi, glas, sep="\n")
assert isic and busi and glas, "attach the ISIC 2018, BUSI and GlaS inputs"
!python -m phdlab.data --dataset isic2018 --src "{os.path.dirname(isic)}" --out {DATA}
!python -m phdlab.data --dataset busi --src "{os.path.dirname(busi)}" --out {DATA}
!python -m phdlab.data --dataset glas --src "{os.path.dirname(glas)}" --out {DATA}
'''),
        ("code", r'''
# GPU check of the six new encoder-decoder pairs (forward, loss, backward; with and without deep supervision)
import torch
from phdlab.models import build_model
from phdlab.models.external import multi_output_loss
from phdlab.losses import structure_loss
from phdlab.utils import count_params
x = torch.randn(2, 3, 256, 256, device="cuda"); y = (torch.rand(2, 1, 256, 256, device="cuda") > 0.7).float()
for enc in ("resnet50", "mit_b2", "tu-pvt_v2_b2"):
    for dec in ("emcad", "gcascade"):
        for ds in (False, True):
            m = build_model(enc, dec, weights=None, img_size=256, deep_supervision=ds).cuda().train()
            with torch.autocast("cuda", dtype=torch.float16):
                out = m(x)
                loss = multi_output_loss(out, y, dec, structure_loss) if isinstance(out, list) else structure_loss(out, y)
            loss.backward()
            m.eval()
            with torch.no_grad():
                assert m(x[:1]).shape == (1, 1, 256, 256)
            print(enc, dec, "ds" if ds else "  ", f"decoder {(count_params(m) - count_params(m.encoder)) / 1e6:.2f} M",
                  f"loss {float(loss):.3f}")
            del m
torch.cuda.empty_cache()
print("GPU check OK")
'''),
        ("code", r'''
!python -m phdlab.runqueue --paper 2 --ext --chunk {CHUNK} --n-chunks {N_CHUNKS} --parallel {PARALLEL} --time-budget-h {BUDGET_H} --data-root {DATA} --out-root /kaggle/working/results
'''),
        ("code", r'''
if CHUNK == 0:
    !python -m phdlab.efficiency --paper 2 --ext --out /kaggle/working/results/efficiency_p2_ext.csv
!cd /kaggle/working && zip -qr results_p2_ext_chunk{CHUNK}.zip results -x "*.pt" && ls -lh results_p2_ext_chunk{CHUNK}.zip
!grep -h "FAILED\|Traceback" /kaggle/working/results/logs/*.log | head
!ls /kaggle/working/results/*/summary.json | wc -l
'''),
    ]


for k in (0, 1):
    p = HERE / f"phdlab_p2_ext_chunk{k}.ipynb"
    p.write_text(json.dumps(nb(cells(k)), indent=1))
    print(p, p.stat().st_size)
