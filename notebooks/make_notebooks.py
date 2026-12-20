"""Generates the three Kaggle notebooks (run: python notebooks/make_notebooks.py)."""
import json
from pathlib import Path

HERE = Path(__file__).parent


def nb(cells):
    out = []
    for kind, src in cells:
        c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
        if kind == "code":
            c.update({"execution_count": None, "outputs": []})
        out.append(c)
    return {"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


SETUP = r'''
import os, sys, subprocess, shutil, glob
os.chdir("/kaggle/working")
# 1) code: upload phdlab_code.zip once as a private Kaggle dataset named "phdlab-code" and attach it
# prefer the phdlab-code dataset over copies inside attached notebook outputs
src = sorted(glob.glob("/kaggle/input/**/phdlab_repo", recursive=True), key=lambda p: ("phdlab-code" not in p, len(p)))
assert src, "attach the 'phdlab-code' dataset (it contains the folder phdlab_repo)"
print("code from", src[0])
if os.path.exists("phdlab_repo"):
    shutil.rmtree("phdlab_repo")
shutil.copytree(src[0], "phdlab_repo")
os.chdir("/kaggle/working/phdlab_repo")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch==0.6.0",
                "pysodmetrics", "fvcore", "scikit-posthocs"], check=True)
import torch; print(torch.__version__, torch.cuda.device_count(), "GPU(s)")
!nvidia-smi --query-gpu=name,memory.total --format=csv
'''

P1 = [
    ("markdown", r'''
# Paper 1 - difficulty-aware frequency gating (training runs)

**Settings (right panel):** Accelerator = *GPU T4 x2*, Internet = *On*, Persistence = *Files only*.

**Inputs to attach (Add Input):**
1. `phdlab-code` - your private dataset with `phdlab_code.zip` (unzipped folder `phdlab_repo`).
2. Polyp data in the PraNet split (1,450 train + 5 test sets). Either attach a Kaggle dataset that contains
   `TrainDataset/` and `TestDataset/`, or leave it out - the cell below downloads a mirror from Hugging Face.
3. `bkai-igh-neopolyp` competition data (join the competition once to accept its rules).
4. Optional: PolypGen (download from Synapse after registration and upload as a private dataset).

**How to run:** set `CHUNK` (0, then 1), click *Save Version -> Save & Run All (Commit)*. When a version finishes,
download its output or attach it as an input of the next version and list it in `PREVIOUS`.
'''),
    ("code", r'''
CHUNK = 0          # 0 or 1  (Paper 1 has 2 chunks of ~8 h each on T4 x2)
N_CHUNKS = 2
PARALLEL = 2       # one run per GPU
BUDGET_H = 11.3    # no new run is started if it would end after this many hours (Kaggle stops at 12 h)
PREVIOUS = []      # e.g. ["/kaggle/input/paper1-chunk0-output/results"] to skip finished runs
'''),
    ("code", SETUP),
    ("code", r'''
DATA = "/kaggle/working/data"
def find(pattern):
    hits = glob.glob(pattern, recursive=True)
    return os.path.dirname(min(hits, key=len)) if hits else None

polyp_src = find("/kaggle/input/**/TrainDataset") or find("/kaggle/input/**/test_kvasir")
if polyp_src is None:
    from huggingface_hub import snapshot_download
    polyp_src = snapshot_download("MedOtter/polyp-seg-generalization-bench", repo_type="dataset",
                                  local_dir="/kaggle/working/src/polyp")
!python -m phdlab.data --dataset polyp --src "{polyp_src}" --out {DATA}

bkai_src = find("/kaggle/input/**/train_gt")
if bkai_src:
    !python -m phdlab.data --dataset bkai --src "{bkai_src}" --out {DATA}
pg_src = find("/kaggle/input/**/images_C1")
if pg_src:
    !python -m phdlab.data --dataset polypgen --src "{os.path.dirname(pg_src)}" --out {DATA}
'''),
    ("code", r'''
prev = " ".join(f'"{p}"' for p in PREVIOUS)
imp = f"--import-results {prev}" if PREVIOUS else ""
!python -m phdlab.runqueue --paper 1 --chunk {CHUNK} --n-chunks {N_CHUNKS} --parallel {PARALLEL} --time-budget-h {BUDGET_H} --data-root {DATA} --out-root /kaggle/working/results {imp}
'''),
    ("code", r'''
if CHUNK == 0:  # speed / size table (needs a GPU, takes ~5 min)
    !python -m phdlab.efficiency --paper 1 --out /kaggle/working/results/efficiency_p1.csv
!cd /kaggle/working && zip -qr results_p1_chunk{CHUNK}.zip results -x "*.pt" && ls -lh results_p1_chunk{CHUNK}.zip
!grep -h "FAILED\|Traceback" /kaggle/working/results/logs/*.log | head
'''),
]

P1S = [
    ("markdown", r"""
# Paper 1 - sensitivity analysis: 80 epochs without early stopping

Baseline, FFE and AFG-CS (MiT-B2, PHD decoder), seeds 0-2, trained for a fixed 80 epochs (patience 80, so early
stopping never fires). Every run is tested twice: with its best-on-validation weights (`per_image.csv`) and with
its last-epoch weights (`per_image_last.csv`). 9 runs, about 3 h on *GPU T4 x2*.

**Settings:** Accelerator = *GPU T4 x2*, Internet = *On*. **Inputs:** the same as the Paper 1 training notebook
(the latest version of `phdlab-code`, which contains `results/paper1/difficulty.csv`, the PraNet polyp data,
`bkai-igh-neopolyp`, PolypGen).

**Run:** *Save Version -> Save & Run All (Commit)*. The last cell runs `analysis.paper1_sensitivity` (blank PolypGen
frames are identified from `results/paper1/difficulty.csv` in the code dataset) and prints Table S8; the tables are
also written to `analysis_p1_sensitivity/`, and the per-image results to `results_p1_sensitivity.zip`.
"""),
    ("code", r"""
PARALLEL = 2
BUDGET_H = 11.3
PREVIOUS = []      # an earlier version of this notebook, if it stopped before all 9 runs were done
"""),
    ("code", SETUP),
    ("code", P1[3][1]),
    ("code", r"""
prev = " ".join(f'"{p}"' for p in PREVIOUS)
imp = f"--import-results {prev}" if PREVIOUS else ""
!python -m phdlab.runqueue --paper 1 --sensitivity --chunk 0 --n-chunks 1 --parallel {PARALLEL} --time-budget-h {BUDGET_H} --data-root {DATA} --out-root /kaggle/working/results {imp}
!cd /kaggle/working && zip -qr results_p1_sensitivity.zip results -x "*.pt" && ls -lh results_p1_sensitivity.zip
!grep -h "FAILED\|Traceback" /kaggle/working/results/logs/*.log | head
"""),
    ("code", r"""
# analysis: FFE and AFG-CS against the baseline as in Table 3 of the article, for the best-on-validation and the
# last-epoch weights; blank PolypGen frames are excluded with the list in results/paper1/difficulty.csv
DIFF = "/kaggle/working/phdlab_repo/results/paper1/difficulty.csv"
!python -m analysis.paper1_sensitivity --results /kaggle/working/results --difficulty {DIFF} --out /kaggle/working/analysis_p1_sensitivity
for f in sorted(glob.glob("/kaggle/working/analysis_p1_sensitivity/*.md")):
    print(open(f, encoding="utf-8").read())
"""),
]

P2 = [
    ("markdown", r'''
# Paper 2 - decoders across modalities (training runs)

**Settings:** Accelerator = *GPU T4 x2*, Internet = *On*.

**Inputs to attach:** `phdlab-code`; ISIC 2018 Task 1 (training input + ground truth; validation/test ground truth if
available); BUSI ("Breast Ultrasound Images Dataset", folders benign/malignant/normal); GlaS (MICCAI 2015, *.bmp files).

Run `CHUNK = 0, 1, 2` as three versions (~6-7 h each on T4 x2).
'''),
    ("code", r'''
CHUNK = 0          # 0, 1 or 2
N_CHUNKS = 3
PARALLEL = 2
BUDGET_H = 11.3    # no new run is started if it would end after this many hours (Kaggle stops at 12 h)
PREVIOUS = []
'''),
    ("code", SETUP),
    ("code", r'''
DATA = "/kaggle/working/data"
def find(pattern):
    hits = glob.glob(pattern, recursive=True)
    return min(hits, key=len) if hits else None

isic = find("/kaggle/input/**/*Training_Input*")
busi = find("/kaggle/input/**/benign")
glas = find("/kaggle/input/**/train_1_anno.bmp")
print(isic, busi, glas, sep="\n")
!python -m phdlab.data --dataset isic2018 --src "{os.path.dirname(isic)}" --out {DATA}
!python -m phdlab.data --dataset busi --src "{os.path.dirname(busi)}" --out {DATA}
!python -m phdlab.data --dataset glas --src "{os.path.dirname(glas)}" --out {DATA}
'''),
    ("code", r'''
prev = " ".join(f'"{p}"' for p in PREVIOUS)
imp = f"--import-results {prev}" if PREVIOUS else ""
!python -m phdlab.runqueue --paper 2 --chunk {CHUNK} --n-chunks {N_CHUNKS} --parallel {PARALLEL} --time-budget-h {BUDGET_H} --data-root {DATA} --out-root /kaggle/working/results {imp}
'''),
    ("code", r'''
if CHUNK == 0:
    !python -m phdlab.efficiency --paper 2 --out /kaggle/working/results/efficiency_p2.csv
!cd /kaggle/working && zip -qr results_p2_chunk{CHUNK}.zip results -x "*.pt" && ls -lh results_p2_chunk{CHUNK}.zip
!grep -h "FAILED\|Traceback" /kaggle/working/results/logs/*.log | head
'''),
]

AN = [
    ("markdown", r'''
# Analysis - all tables and figures for both manuscripts (CPU is enough)

Attach: `phdlab-code`, every finished training output (all chunks of both papers), and the same data inputs as in the
training notebooks (needed for difficulty descriptors and qualitative figures). Download `manuscript_numbers.zip` at the
end: every table is a .csv + .md file named after its manuscript table number.
'''),
    ("code", SETUP.replace("!nvidia-smi --query-gpu=name,memory.total --format=csv", "")),
    ("code", r'''
RESULTS = sorted({os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/summary.json", recursive=True)})
print(len(RESULTS), "result folders"); res = " ".join(f'"{r}"' for r in RESULTS)
DATA = "/kaggle/working/data"
# re-create the index files exactly as in the training notebooks (same fixed split seed)
def find(pattern):
    hits = glob.glob(pattern, recursive=True)
    return min(hits, key=len) if hits else None
if not (find("/kaggle/input/**/TrainDataset") or find("/kaggle/input/**/test_kvasir")):
    from huggingface_hub import snapshot_download  # same mirror as in the Paper 1 notebook
    snapshot_download("MedOtter/polyp-seg-generalization-bench", repo_type="dataset", local_dir="/kaggle/working/src/polyp")
    !python -m phdlab.data --dataset polyp --src /kaggle/working/src/polyp --out {DATA}
# (key, patterns, levels to go up from the hit) - the same source folders as in the training notebooks
for key, pats, up in (("polyp", ["/kaggle/input/**/TrainDataset", "/kaggle/input/**/test_kvasir"], 1),
                      ("bkai", ["/kaggle/input/**/train_gt"], 1), ("polypgen", ["/kaggle/input/**/images_C1"], 2),
                      ("isic2018", ["/kaggle/input/**/*Training_Input*"], 1),
                      ("busi", ["/kaggle/input/**/benign"], 1), ("glas", ["/kaggle/input/**/train_1_anno.bmp"], 1)):
    hits = [find(p) for p in pats if find(p)]
    if hits:
        src = hits[0]
        for _ in range(up):
            src = os.path.dirname(src)
        !python -m phdlab.data --dataset {key} --src "{src}" --out {DATA}
eff1 = find("/kaggle/input/**/efficiency_p1.csv") or ""
eff2 = find("/kaggle/input/**/efficiency_p2.csv") or ""
!python -m analysis.paper1_stats --results {res} --data-root {DATA} --efficiency "{eff1}" --out /kaggle/working/analysis_p1
!python -m analysis.qualitative --paper 1 --results {res} --data-root {DATA} --out /kaggle/working/analysis_p1
!python -m analysis.paper2_stats --results {res} --efficiency "{eff2}" --data-root {DATA} --out /kaggle/working/analysis_p2
!python -m analysis.qualitative --paper 2 --results {res} --data-root {DATA} --out /kaggle/working/analysis_p2
!cd /kaggle/working && zip -qr manuscript_numbers.zip analysis_p1 analysis_p2 && ls -lh manuscript_numbers.zip
'''),
    ("code", r'''
# print every table into the log, so the numbers can be read without downloading anything
for d in ("/kaggle/working/analysis_p1", "/kaggle/working/analysis_p2"):
    for f in sorted(glob.glob(d + "/*.md")):
        print("=" * 100); print(f); print(open(f, encoding="utf-8").read())
'''),
]

SMOKE = [
    ("markdown", r"""
# Smoke test on Kaggle - data preparation, a few 1-epoch GPU runs and the speed benchmark (~30 min)

Attach the same inputs as the training notebooks (code + all datasets). Accelerator = GPU T4 x2, Internet = On.
Every check prints OK or FAILED; nothing here is used in the papers.
"""),
    ("code", SETUP),
    ("code", r"""
DATA = "/kaggle/working/data"
def find(pattern):
    hits = glob.glob(pattern, recursive=True)
    return min(hits, key=len) if hits else None
for p in sorted(glob.glob("/kaggle/input/*")):
    print("input:", p, os.listdir(p)[:8])
polyp_hit = find("/kaggle/input/**/TrainDataset") or find("/kaggle/input/**/test_kvasir")
polyp_src = os.path.dirname(polyp_hit) if polyp_hit else None
if polyp_src is None:
    from huggingface_hub import snapshot_download
    polyp_src = snapshot_download("MedOtter/polyp-seg-generalization-bench", repo_type="dataset",
                                  local_dir="/kaggle/working/src/polyp")
!python -m phdlab.data --dataset polyp --src "{polyp_src}" --out {DATA}
for key, pat, up in (("bkai", "/kaggle/input/**/train_gt", 1), ("polypgen", "/kaggle/input/**/images_C1", 2),
                     ("isic2018", "/kaggle/input/**/*Training_Input*", 1), ("busi", "/kaggle/input/**/benign", 1),
                     ("glas", "/kaggle/input/**/train_1_anno.bmp", 1)):
    hit = find(pat)
    if hit is None:
        print(f"[smoke] {key}: not attached"); continue
    src = hit
    for _ in range(up):
        src = os.path.dirname(src)
    !python -m phdlab.data --dataset {key} --src "{src}" --out {DATA}
import pandas as pd
for key in ("polyp", "bkai", "polypgen", "isic2018", "busi", "glas"):
    f = os.path.join(DATA, key, "index.csv")
    if os.path.exists(f):
        d = pd.read_csv(f); print(key, len(d), d.groupby(["split", "subset"]).size().to_dict())
"""),
    ("code", r"""
import json
OUT = "/kaggle/working/smoke_results"
def tiny(*args):
    cmd = [sys.executable, "-m", "phdlab.train", *args, "--data-root", DATA, "--out-root", OUT,
           "--epochs", "1", "--max-train-batches", "4", "--patience", "1", "--batch-size", "8", "--seed", "0"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    ok = r.returncode == 0
    print("OK    " if ok else "FAILED", " ".join(args))
    if not ok:
        print(r.stdout[-2500:]); print(r.stderr[-2500:])
    return ok
p1 = ["--paper", "1", "--dataset", "polyp", "--decoder", "phd", "--img-size", "352"]
tiny(*p1, "--encoder", "mit_b2", "--freq", "afg_cs", "--sod", "pranet", "--extra-test", "bkai,polypgen")
tiny(*p1, "--encoder", "mit_b2", "--freq", "ffe", "--sod", "none")
tiny(*p1, "--encoder", "tu-pvt_v2_b2", "--freq", "afg_cs", "--sod", "none")
for ds in ("isic2018", "busi", "glas"):
    if os.path.exists(os.path.join(DATA, ds, "index.csv")):
        p2 = ["--paper", "2", "--dataset", ds, "--img-size", "256", "--surface", "--sod", "none"]
        tiny(*p2, "--encoder", "mit_b2", "--decoder", "phd")
        tiny(*p2, "--encoder", "resnet50", "--decoder", "unet")
        tiny(*p2, "--encoder", "tu-pvt_v2_b2", "--decoder", "segformer")
        tiny(*p2, "--encoder", "mit_b2", "--decoder", "fpn")
        if ds == "busi":  # PHD ablation code paths (bridge removed, constant ladder, full-resolution head)
            tiny(*p2, "--encoder", "mit_b2", "--decoder", "phd", "--no-bridge", "--ladder", "const128",
                 "--head", "full", "--fusion-convs", "1", "--run-name", "smoke_busi_ablation")
for f in sorted(glob.glob(OUT + "/*/summary.json")):
    s = json.load(open(f)); print(os.path.basename(os.path.dirname(f)), {k: s[k] for k in list(s)[:6]})
"""),
    ("code", r"""
!python -m phdlab.efficiency --paper 1 --out /kaggle/working/smoke_eff_p1.csv
!head -20 /kaggle/working/smoke_eff_p1.csv
"""),
]

for name, cells in (("paper1_kaggle.ipynb", P1), ("paper1_sensitivity_kaggle.ipynb", P1S), ("paper2_kaggle.ipynb", P2), ("analysis_kaggle.ipynb", AN),
                    ("smoke_kaggle.ipynb", SMOKE)):
    (HERE / name).write_text(json.dumps(nb(cells), indent=1), encoding="utf-8")
    print("wrote", HERE / name)
