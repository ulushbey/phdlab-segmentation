"""Train one configuration with one seed, select the checkpoint on the held-out validation split,
then evaluate it once on every test subset.

Outputs in <out-root>/<run-name>/:
    config.json     all arguments + parameter counts
    train_log.csv   epoch, train_loss, val_dice, lr, seconds
    per_image.csv   one row per test image (metrics + gate statistics for frequency gates)
    summary.json    per-subset means, best epoch, timings  (its presence marks the run as done)
    preds/          binary prediction PNGs (only with --save-preds)
    best.pt         only with --keep-ckpt

A run that is interrupted resumes from last.pt when started again with the same arguments.

Example:
    python -m phdlab.train --paper 1 --data-root data --dataset polyp --extra-test bkai,polypgen \
        --encoder mit_b2 --decoder phd --freq afg_cs --seed 0 --out-root results
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import EvalDataset, TrainDataset, load_index
from .losses import structure_loss
from .metrics import per_image
from .models import DECODERS, FREQ_KINDS, build_model
from .models.external import multi_output_loss
from .utils import count_params, get_device, save_json, seed_worker, set_seed, short_encoder

PRANET_TESTS = ("Kvasir", "CVC-ClinicDB", "CVC-ColonDB", "ETIS", "CVC-300")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper", type=int, default=1, choices=(1, 2))
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--dataset", required=True, help="polyp | isic2018 | busi | glas")
    ap.add_argument("--extra-test", default="", help="comma list of extra test indices, e.g. bkai,polypgen")
    ap.add_argument("--encoder", default="mit_b2")
    ap.add_argument("--decoder", default="phd", choices=DECODERS)
    ap.add_argument("--freq", default="none", choices=FREQ_KINDS)
    ap.add_argument("--tau", type=float, default=0.25)
    ap.add_argument("--ladder", default="pow2", choices=("pow2", "enc", "const128", "const256"))
    ap.add_argument("--no-dec-proj", action="store_true")
    ap.add_argument("--no-skip-proj", action="store_true")
    ap.add_argument("--no-bridge", action="store_true")
    ap.add_argument("--fusion-convs", type=int, default=2)
    ap.add_argument("--head", default="h4", choices=("h4", "full"))
    ap.add_argument("--deep-supervision", action="store_true",
                    help="emcad/gcascade only: train with the multi-output loss of the official training scripts")
    ap.add_argument("--weights", default="imagenet")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--img-size", type=int, default=352)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--gain-lr-mult", type=float, default=1.0,
                    help="learning-rate multiplier for the per-channel gains of the static modules (ffe, shg)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--metric-procs", type=int, default=2, help="CPU processes for test metrics")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--sod", default="pranet", choices=("pranet", "all", "none"),
                    help="where to compute S/E/wF-measures (slow on large images)")
    ap.add_argument("--surface", action="store_true", help="compute HD95 and NSD")
    ap.add_argument("--eval-max-side", type=int, default=1024)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--save-preds", action="store_true")
    ap.add_argument("--keep-ckpt", action="store_true")
    ap.add_argument("--also-eval-last", action="store_true",
                    help="also evaluate the final-epoch weights on the test sets (per_image_last.csv)")
    ap.add_argument("--max-train-batches", type=int, default=0, help="smoke tests only")
    return ap.parse_args(argv)


def run_name(a) -> str:
    if a.run_name:
        return a.run_name
    n = f"p{a.paper}_{a.dataset}_{short_encoder(a.encoder)}_{a.decoder}"
    if a.freq != "none":
        n += f"_{a.freq}"
        if a.freq in ("ffe", "shg", "afg_c", "afg_s", "afg_cs", "afg_cs_u") and abs(a.tau - 0.25) > 1e-9:
            n += f"_t{a.tau:g}"
        if abs(getattr(a, "gain_lr_mult", 1.0) - 1.0) > 1e-9:
            n += f"_glr{a.gain_lr_mult:g}"
    if a.decoder == "phd":
        if a.ladder != "pow2":
            n += f"_L{a.ladder}"
        if a.no_dec_proj:
            n += "_noDP"
        if a.no_skip_proj:
            n += "_noSP"
        if a.no_bridge:
            n += "_noBR"
        if a.fusion_convs != 2:
            n += f"_fc{a.fusion_convs}"
        if a.head != "h4":
            n += f"_H{a.head}"
    if getattr(a, "deep_supervision", False):
        n += "_ds"
    return n + f"_s{a.seed}"


def phd_opts(a) -> dict:
    return dict(ladder=a.ladder, proj_decoder=not a.no_dec_proj, proj_skip=not a.no_skip_proj,
                bridge=not a.no_bridge, fusion_convs=a.fusion_convs, head=a.head)


@torch.no_grad()
def validate(model, dl, dev, use_amp) -> float:
    model.eval()
    scores = []
    for x, y in dl:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        p = (torch.sigmoid(logits.float()) >= 0.5).float()
        tp = (p * y).sum((1, 2, 3))
        den = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
        d = torch.where(den > 0, 2 * tp / den.clamp_min(1e-8), torch.ones_like(den))
        scores.append(d.cpu())
    return float(torch.cat(scores).mean())


def _metric_job(args):
    prob_u8, gt, with_sod, with_surface = args
    return per_image(prob_u8.astype(np.float32) / 255.0, gt, with_sod=with_sod, with_surface=with_surface)


@torch.no_grad()
def evaluate(model, df, a, dev, use_amp, pred_dir=None):
    model.eval()
    ds = EvalDataset(df, a.img_size, a.eval_max_side)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=a.workers)
    rows, jobs = [], []
    ex = ProcessPoolExecutor(max_workers=a.metric_procs) if a.metric_procs > 1 else None
    for x, m, i in dl:
        i = int(i)
        r = df.iloc[i]
        x = x.to(dev)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        gstats = model.gate_stats() if hasattr(model, "gate_stats") else {}
        h, w = m.shape[-2:]
        prob = torch.sigmoid(F.interpolate(logits.float(), size=(h, w), mode="bilinear", align_corners=False))[0, 0]
        prob_u8 = (prob * 255.0 + 0.5).clamp(0, 255).byte().cpu().numpy()
        gt = m[0].numpy().astype(bool)
        with_sod = a.sod == "all" or (a.sod == "pranet" and r.subset in PRANET_TESTS)
        row = {"subset": r.subset, "image_id": Path(r.image).stem, "h": h, "w": w,
               **{k: float(v[0]) for k, v in gstats.items()}}
        rows.append(row)
        job = (prob_u8, gt, with_sod, a.surface)
        jobs.append(ex.submit(_metric_job, job) if ex else _metric_job(job))
        if pred_dir is not None:
            d = Path(pred_dir) / r.subset
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{row['image_id']}.png"), ((prob_u8 >= 128) * 255).astype(np.uint8))
    for row, j in zip(rows, jobs):
        row.update(j.result() if ex else j)
    if ex:
        ex.shutdown()
    return rows


def main(argv=None):
    a = parse_args(argv)
    name = run_name(a)
    run_dir = Path(a.out_root) / name
    if (run_dir / "summary.json").exists():
        print(f"[skip] {name} already finished")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(a.seed)
    dev = get_device()
    use_amp = dev.type == "cuda" and not a.no_amp
    t_start = time.time()

    idx = load_index(a.data_root, a.dataset)
    tr_df, va_df, te_df = idx[idx.split == "train"], idx[idx.split == "val"], idx[idx.split == "test"]
    test_frames = [te_df]
    for key in [k.strip() for k in a.extra_test.split(",") if k.strip()]:
        try:
            test_frames.append(load_index(a.data_root, key))
        except FileNotFoundError:
            print(f"[warn] extra test set '{key}' is not prepared - skipped")
    test_df = pd.concat(test_frames, ignore_index=True)

    print(f"[{name}] train={len(tr_df)} val={len(va_df)} test={len(test_df)} device={dev} amp={use_amp}")
    train_ds = TrainDataset(tr_df, a.img_size, augment=True)
    val_ds = TrainDataset(va_df, a.img_size, augment=False)
    g = torch.Generator()
    g.manual_seed(a.seed)
    train_dl = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, drop_last=True, num_workers=a.workers,
                          pin_memory=dev.type == "cuda", worker_init_fn=seed_worker, generator=g,
                          persistent_workers=a.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers)

    model = build_model(a.encoder, a.decoder, a.weights, a.freq, a.tau, phd_opts(a) if a.decoder == "phd" else None,
                        img_size=a.img_size, deep_supervision=a.deep_supervision).to(dev)
    n_total = count_params(model)
    n_enc = count_params(model.encoder)
    if abs(a.gain_lr_mult - 1.0) > 1e-9:
        from .models.frequency import StaticHFGain
        gains = [m.gamma for m in model.modules() if isinstance(m, StaticHFGain)]
        if not gains:
            raise SystemExit("--gain-lr-mult needs a static gain module (--freq ffe or shg)")
        ids = {id(p) for p in gains}
        rest = [p for p in model.parameters() if id(p) not in ids]
        opt = torch.optim.AdamW([{"params": rest}, {"params": gains, "lr": a.lr * a.gain_lr_mult}],
                                lr=a.lr, weight_decay=a.wd)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.lr * 0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    cfg = {**vars(a), "run_name": name, "params_total": n_total, "params_encoder": n_enc,
           "params_decoder": n_total - n_enc, "n_train": len(tr_df), "n_val": len(va_df),
           "torch": torch.__version__, "python": sys.version.split()[0]}
    save_json(cfg, run_dir / "config.json")

    start_ep, best, best_ep, bad, log = 0, -1.0, -1, 0, []
    last = run_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_ep, best, best_ep, bad, log = ck["epoch"] + 1, ck["best"], ck["best_ep"], ck["bad"], ck["log"]
        print(f"[resume] from epoch {start_ep}")

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for ep in range(start_ep, a.epochs):
        if bad >= a.patience:
            break
        t0 = time.time()
        model.train()
        losses = []
        for bi, (x, y) in enumerate(train_dl):
            if a.max_train_batches and bi >= a.max_train_batches:
                break
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                if isinstance(logits, (list, tuple)):  # deep supervision (external decoders only)
                    loss = multi_output_loss(logits, y, a.decoder, structure_loss)
                else:
                    loss = structure_loss(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        sched.step()
        vd = validate(model, val_dl, dev, use_amp)
        if vd > best + 1e-4:
            best, best_ep, bad = vd, ep, 0
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            bad += 1
        log.append({"epoch": ep, "train_loss": float(np.mean(losses)) if losses else float("nan"), "val_dice": vd,
                    "lr": opt.param_groups[0]["lr"], "seconds": time.time() - t0})
        print(f"[{name}] ep {ep:3d} loss {log[-1]['train_loss']:.4f} val_dice {vd:.4f} best {best:.4f}@{best_ep} ({log[-1]['seconds']:.0f}s)", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep, "best": best, "best_ep": best_ep, "bad": bad, "log": log}, last)
    pd.DataFrame(log).to_csv(run_dir / "train_log.csv", index=False)
    train_seconds = time.time() - t_start
    peak_train_mem = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else float("nan")

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=dev))
    t1 = time.time()
    rows = evaluate(model, test_df, a, dev, use_amp, run_dir / "preds" if a.save_preds else None)
    per = pd.DataFrame(rows)
    for k, v in (("paper", a.paper), ("dataset", a.dataset), ("encoder", a.encoder), ("decoder", a.decoder),
                 ("freq", a.freq), ("tau", a.tau), ("ladder", a.ladder), ("no_dec_proj", a.no_dec_proj),
                 ("no_skip_proj", a.no_skip_proj), ("no_bridge", a.no_bridge), ("fusion_convs", a.fusion_convs),
                 ("head", a.head), ("deep_supervision", a.deep_supervision), ("seed", a.seed), ("run", name)):
        per[k] = v
    per.to_csv(run_dir / "per_image.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    metric_cols = [c for c in ("dice", "iou", "mae", "sm", "em", "wfm", "hd95", "nsd") if c in per]
    summary = {
        "run": name, "best_epoch": best_ep, "best_val_dice": best, "epochs_run": len(log),
        "train_seconds": train_seconds, "eval_seconds": time.time() - t1, "peak_train_mem_gb": peak_train_mem,
        "params_total": n_total, "params_decoder": n_total - n_enc,
        "subsets": {s: {c: float(g[c].mean()) for c in metric_cols if g[c].notna().any()} | {"n": int(len(g))}
                    for s, g in per.groupby("subset")},
    }
    if a.also_eval_last and last.exists():
        # sensitivity analysis: the same run, evaluated with the weights of its last epoch instead of the selected one
        model.load_state_dict(torch.load(last, map_location=dev, weights_only=False)["model"])
        per_l = pd.DataFrame(evaluate(model, test_df, a, dev, use_amp, None))
        for col in per.columns:
            if col not in per_l.columns:
                per_l[col] = per[col].iloc[0]
        per_l.to_csv(run_dir / "per_image_last.csv", index=False, quoting=csv.QUOTE_MINIMAL)
        summary["last_epoch"] = len(log) - 1
        summary["subsets_last"] = {s_: {c: float(g[c].mean()) for c in metric_cols if c in g and g[c].notna().any()} | {"n": int(len(g))}
                                   for s_, g in per_l.groupby("subset")}
    save_json(summary, run_dir / "summary.json")
    last.unlink(missing_ok=True)
    if not a.keep_ckpt:
        (run_dir / "best.pt").unlink(missing_ok=True)
    print(f"[done] {name}: " + ", ".join(f"{s}={v['dice']:.4f}" for s, v in summary["subsets"].items()))


if __name__ == "__main__":
    main()
