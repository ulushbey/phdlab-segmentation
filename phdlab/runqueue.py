"""Experiment queues for both papers, split into chunks that fit one Kaggle session.

    python -m phdlab.runqueue --paper 1 --list                    # show runs and chunk plan
    python -m phdlab.runqueue --paper 1 --chunk 0 --n-chunks 4 \
        --data-root /kaggle/working/data --out-root /kaggle/working/results --parallel 2

* Finished runs (summary.json present) are skipped, so a chunk can be restarted safely.
* --import-results copies finished runs from earlier Kaggle versions (attached as inputs).
* --time-budget-h stops launching new runs when the estimated time would exceed the budget.
* --parallel 2 runs two trainings at once, one per GPU (Kaggle "GPU T4 x2").
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SEEDS = (0, 1, 2)

# rough minutes per run on one T4 (used only to balance chunks and the time guard)
BASE_MIN = {"polyp": 55, "isic2018": 35, "busi": 14, "glas": 7}
ENC_FACTOR = {"mit_b2": 1.0, "tu-pvt_v2_b2": 1.05, "resnet50": 0.8, "tu-convnext_tiny": 1.1}
DEC_FACTOR = {"phd": 1.0, "unet": 1.1, "fpn": 1.0, "segformer": 0.95, "upernet": 1.1, "emcad": 1.0, "gcascade": 1.3}


def _cost(r):
    if "cost_min" in r:
        return r["cost_min"]
    return BASE_MIN[r["dataset"]] * ENC_FACTOR.get(r["encoder"], 1.0) * DEC_FACTOR.get(r["decoder"], 1.0)


def paper1_runs(optional=False):
    """Primary method declared in advance: afg_cs (channel+spatial, signed gate, tau = 0.25)."""
    common = dict(paper=1, dataset="polyp", extra_test="bkai,polypgen", img_size=352, epochs=80, patience=15,
                  sod="pranet", surface=False)
    runs = []
    for s in SEEDS:
        for f in ("none", "ffe", "shg", "se", "fca", "afg_cs", "afg_c", "afg_s", "afg_cs_u"):
            runs.append({**common, "encoder": "mit_b2", "decoder": "phd", "freq": f, "seed": s})
        for t in (0.125, 0.5):
            runs.append({**common, "encoder": "mit_b2", "decoder": "phd", "freq": "afg_cs", "tau": t, "seed": s})
        for f in ("none", "afg_cs"):
            runs.append({**common, "encoder": "tu-pvt_v2_b2", "decoder": "phd", "freq": f, "seed": s})
        if optional:
            runs.append({**common, "encoder": "tu-pvt_v2_b2", "decoder": "phd", "freq": "ffe", "seed": s})
    return runs


def paper1_sensitivity_runs():
    """Sensitivity analysis for Paper 1: baseline, FFE and AFG-CS trained for a fixed 80 epochs without early stopping.
    Each run is evaluated twice on the test sets: with the best-on-validation weights and with the last-epoch weights."""
    common = dict(paper=1, dataset="polyp", extra_test="bkai,polypgen", img_size=352, epochs=80, patience=80,
                  sod="pranet", surface=False, tag="fix80", also_eval_last=True,
                  cost_min=40)  # 80 epochs x ~0.46 min per epoch on one T4, measured on the main Paper 1 runs
    return [{**common, "encoder": "mit_b2", "decoder": "phd", "freq": f, "seed": s}
            for s in SEEDS for f in ("none", "ffe", "afg_cs")]


def paper1_revision_runs():
    """Revision runs for Paper 1, all with the fixed-length protocol of paper1_sensitivity_runs (80 epochs, no early
    stopping, tested with the best-on-validation and the last-epoch weights):
      * the attention controls SE and FCA, seeds 0-2 (do their losses survive a fixed training length?)
      * afg_cs_full, the same gate applied to the whole feature instead of F_H (isolates the frequency split), seeds 0-2
      * FFE with a 100x learning rate for its per-channel gains, so that the gain can move away from sigma(-4), seeds 0-2
      * two more seeds (3, 4) of the baseline and AFG-CS, so that run-level tests have five runs per arm.
    16 runs; the order below is also the priority order."""
    common = dict(paper=1, dataset="polyp", extra_test="bkai,polypgen", img_size=352, epochs=80, patience=80,
                  sod="pranet", surface=False, tag="fix80", also_eval_last=True,
                  cost_min=50)  # measured: 9 fixed-length runs took 3.67 h on two T4s, i.e. ~49 min per run per GPU
    runs = []
    for s in SEEDS:
        for f in ("se", "fca", "afg_cs_full"):
            runs.append({**common, "encoder": "mit_b2", "decoder": "phd", "freq": f, "seed": s})
        runs.append({**common, "encoder": "mit_b2", "decoder": "phd", "freq": "ffe", "gain_lr_mult": 100, "seed": s})
    for s in (3, 4):
        for f in ("none", "afg_cs"):
            runs.append({**common, "encoder": "mit_b2", "decoder": "phd", "freq": f, "seed": s})
    return runs


P2_DATASETS = ("isic2018", "busi", "glas")
P2_EPOCHS = {"isic2018": (40, 10), "busi": (100, 20), "glas": (200, 30)}


def paper2_runs(optional=False):
    runs = []
    encoders = ["resnet50", "mit_b2", "tu-pvt_v2_b2"] + (["tu-convnext_tiny"] if optional else [])
    decoders = ["unet", "fpn", "segformer", "phd"] + (["upernet"] if optional else [])
    for s in SEEDS:
        for ds in P2_DATASETS:
            ep, pat = P2_EPOCHS[ds]
            common = dict(paper=2, dataset=ds, img_size=256, epochs=ep, patience=pat, sod="none", surface=True)
            for e in encoders:
                for d in decoders:
                    runs.append({**common, "encoder": e, "decoder": d, "seed": s})
            if ds in ("busi", "glas"):  # PHD component ablations, MiT-B2 encoder
                for abl in ({"no_dec_proj": True}, {"no_skip_proj": True}, {"no_bridge": True}, {"fusion_convs": 1},
                            {"ladder": "enc"}, {"ladder": "const128"}, {"head": "full"}):
                    runs.append({**common, "encoder": "mit_b2", "decoder": "phd", "seed": s, **abl})
    return runs


P2_EXT_DECODERS = ("emcad", "gcascade")


def paper2_ext_runs(with_ds=True):
    """Extension of Paper 2: EMCAD (CVPR 2024) and G-CASCADE (WACV 2024), two decoders designed for hierarchical
    transformer features, in the same factorial design and recipe as paper2_runs (3 encoders x 3 datasets x 3 seeds,
    54 runs, one output, one loss). Then, last in each chunk, both decoders trained as their authors train them,
    with the multi-output loss of the official scripts, on PVTv2-B2, their own encoder (18 runs)."""
    runs = []
    for s in SEEDS:
        for ds in P2_DATASETS:
            ep, pat = P2_EPOCHS[ds]
            common = dict(paper=2, dataset=ds, img_size=256, epochs=ep, patience=pat, sod="none", surface=True)
            for e in ("resnet50", "mit_b2", "tu-pvt_v2_b2"):
                for d in P2_EXT_DECODERS:
                    runs.append({**common, "encoder": e, "decoder": d, "seed": s})
    if with_ds:
        for s in SEEDS:
            for ds in P2_DATASETS:
                ep, pat = P2_EPOCHS[ds]
                common = dict(paper=2, dataset=ds, img_size=256, epochs=ep, patience=pat, sod="none", surface=True)
                for d in P2_EXT_DECODERS:
                    runs.append({**common, "encoder": "tu-pvt_v2_b2", "decoder": d, "seed": s,
                                 "deep_supervision": True})
    return runs


def to_argv(r, data_root, out_root, workers, keep_first_seed=True):
    if r.get("tag"):
        keep_first_seed = False  # sensitivity runs keep neither predictions nor weights
    argv = ["--paper", str(r["paper"]), "--data-root", data_root, "--out-root", out_root, "--dataset", r["dataset"],
            "--encoder", r["encoder"], "--decoder", r["decoder"], "--seed", str(r["seed"]),
            "--img-size", str(r["img_size"]), "--epochs", str(r["epochs"]), "--patience", str(r["patience"]),
            "--sod", r["sod"], "--workers", str(workers)]
    if r.get("extra_test"):
        argv += ["--extra-test", r["extra_test"]]
    if r.get("freq", "none") != "none":
        argv += ["--freq", r["freq"]]
    if r.get("gain_lr_mult", 1) != 1:
        argv += ["--gain-lr-mult", str(r["gain_lr_mult"])]
    if "tau" in r:
        argv += ["--tau", str(r["tau"])]
    if r.get("surface"):
        argv += ["--surface"]
    for flag in ("no_dec_proj", "no_skip_proj", "no_bridge"):
        if r.get(flag):
            argv += ["--" + flag.replace("_", "-")]
    if r.get("fusion_convs", 2) != 2:
        argv += ["--fusion-convs", str(r["fusion_convs"])]
    if r.get("ladder", "pow2") != "pow2":
        argv += ["--ladder", r["ladder"]]
    if r.get("head", "h4") != "h4":
        argv += ["--head", r["head"]]
    if r.get("deep_supervision"):
        argv += ["--deep-supervision"]
    if keep_first_seed and r["seed"] == 0:
        argv += ["--save-preds", "--keep-ckpt"]
    if r.get("also_eval_last"):
        argv += ["--also-eval-last"]
    if r.get("tag"):
        from .train import parse_args, run_name
        argv += ["--run-name", f"{run_name(parse_args(argv))}_{r['tag']}"]
    return argv


def plan_chunks(runs, n_chunks):
    """Longest-processing-time-first assignment -> balanced, deterministic chunks."""
    order = sorted(range(len(runs)), key=lambda i: (-_cost(runs[i]), i))
    loads, chunks = [0.0] * n_chunks, [[] for _ in range(n_chunks)]
    for i in order:
        k = loads.index(min(loads))
        chunks[k].append(i)
        loads[k] += _cost(runs[i])
    return [sorted(c) for c in chunks], loads


def _name(r):
    from .train import parse_args, run_name
    return run_name(parse_args(to_argv(r, "x", "x", 1)))


def import_results(src_dirs, out_root):
    n = 0
    for src in src_dirs:
        for summ in Path(src).rglob("summary.json"):
            dst = Path(out_root) / summ.parent.name
            if not (dst / "summary.json").exists():
                shutil.copytree(summ.parent, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.pt"))
                n += 1
    print(f"[import] {n} finished runs copied into {out_root}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper", type=int, required=True, choices=(1, 2))
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--n-chunks", type=int, default=1)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out-root", default="results")
    ap.add_argument("--parallel", type=int, default=1, help="number of GPUs to use (one run per GPU)")
    ap.add_argument("--workers", type=int, default=0, help="DataLoader workers per run (0 = auto)")
    ap.add_argument("--time-budget-h", type=float, default=11.3)
    ap.add_argument("--optional", action="store_true", help="add the optional runs")
    ap.add_argument("--import-results", nargs="*", default=[])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--sensitivity", action="store_true",
                    help="Paper 1 only: fixed-80-epoch runs without early stopping (baseline, FFE, AFG-CS)")
    ap.add_argument("--ext", action="store_true",
                    help="Paper 2 only: the EMCAD and G-CASCADE extension (54 runs + 18 deep-supervision runs)")
    ap.add_argument("--no-ds", action="store_true", help="with --ext: leave out the 18 deep-supervision runs")
    ap.add_argument("--revision", action="store_true",
                    help="Paper 1 only: the 16 fixed-length revision runs (SE, FCA, AFG-CS-full, FFE with fast gains, seeds 3-4)")
    a = ap.parse_args()

    if (a.sensitivity or a.revision) and a.paper != 1:
        raise SystemExit("--sensitivity and --revision exist for Paper 1 only")
    if a.ext and a.paper != 2:
        raise SystemExit("--ext exists for Paper 2 only")
    if a.ext:
        runs = paper2_ext_runs(with_ds=not a.no_ds)
    elif a.revision:
        runs = paper1_revision_runs()
    elif a.sensitivity:
        runs = paper1_sensitivity_runs()
    else:
        runs = paper1_runs(a.optional) if a.paper == 1 else paper2_runs(a.optional)
    chunks, loads = plan_chunks(runs, a.n_chunks)
    if a.list:
        print(f"Paper {a.paper}: {len(runs)} runs, ~{sum(_cost(r) for r in runs) / 60:.1f} GPU-hours (single T4 estimate)")
        for k, (c, l) in enumerate(zip(chunks, loads)):
            print(f"  chunk {k}: {len(c)} runs, ~{l / 60:.1f} GPU-h  (~{l / 60 / max(1, a.parallel):.1f} h wall with --parallel {a.parallel})")
        return

    Path(a.out_root).mkdir(parents=True, exist_ok=True)
    if a.import_results:
        import_results(a.import_results, a.out_root)
    todo = [runs[i] for i in chunks[a.chunk]]
    todo = [r for r in todo if not (Path(a.out_root) / _name(r) / "summary.json").exists()]
    workers = a.workers or max(1, (os.cpu_count() or 2) // a.parallel - 1)
    logs = Path(a.out_root) / "logs"
    logs.mkdir(exist_ok=True)
    print(f"[queue] paper {a.paper} chunk {a.chunk}/{a.n_chunks}: {len(todo)} runs to do, parallel={a.parallel}")

    t0, slots, pending = time.time(), {}, list(todo)
    ratios = []  # actual / estimated duration of the runs finished in this session
    while pending or slots:
        for gpu in range(a.parallel):
            if gpu in slots or not pending:
                continue
            r = pending[0]
            spent_h = (time.time() - t0) / 3600
            # the fixed estimate is scaled up (never down) once real run times are known
            scale = max(1.0, sum(ratios) / len(ratios)) if ratios else 1.0
            est_h = _cost(r) / 60 * scale
            if spent_h + est_h > a.time_budget_h:
                print(f"[queue] time budget reached ({spent_h:.2f} h spent, next run ~{est_h:.2f} h) - "
                      f"{len(pending)} runs left for the next session")
                pending = []
                break
            pending.pop(0)
            name = _name(r)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
            cmd = [sys.executable, "-m", "phdlab.train"] + to_argv(r, a.data_root, a.out_root, workers)
            f = open(logs / f"{name}.log", "a")
            print(f"[launch gpu{gpu}] {name}  (estimate {est_h:.2f} h)", flush=True)
            slots[gpu] = (subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env), f, name, time.time(), r)
        for gpu, (p, f, name, t_start, r) in list(slots.items()):
            if p.poll() is not None:
                f.close()
                took_h = (time.time() - t_start) / 3600
                if p.returncode == 0:
                    ratios.append(took_h / (_cost(r) / 60))
                    status = "ok"
                else:
                    status = f"FAILED (code {p.returncode}) - see logs/{name}.log"
                print(f"[finish gpu{gpu}] {name}: {status}  took {took_h:.2f} h  "
                      f"[session {(time.time() - t0) / 3600:.2f} h]", flush=True)
                del slots[gpu]
        time.sleep(5)
    print("[queue] done", flush=True)


if __name__ == "__main__":
    main()
