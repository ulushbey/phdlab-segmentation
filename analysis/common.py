"""Loading finished runs and shared statistics helpers (both papers)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PRANET = ["Kvasir", "CVC-ClinicDB", "CVC-ColonDB", "ETIS", "CVC-300"]
SEEN, UNSEEN = ["Kvasir", "CVC-ClinicDB"], ["CVC-ColonDB", "ETIS", "CVC-300"]
POLYPGEN = [f"PolypGen-C{k}" for k in range(1, 7)]


def load_results(roots):
    """Read every finished run (per_image.csv + summary.json) under the given folders."""
    frames, summ = [], []
    for root in roots:
        for p in sorted(Path(root).rglob("per_image.csv")):
            if not (p.parent / "summary.json").exists():
                continue
            frames.append(pd.read_csv(p))
            s = json.loads((p.parent / "summary.json").read_text())
            c = json.loads((p.parent / "config.json").read_text())
            summ.append({"run": s["run"], "best_epoch": s["best_epoch"], "epochs_run": s["epochs_run"],
                         "train_h": s["train_seconds"] / 3600, "peak_mem_gb": s.get("peak_train_mem_gb"),
                         "params_M": c["params_total"] / 1e6, "decoder_params_M": c["params_decoder"] / 1e6})
    if not frames:
        raise SystemExit(f"no finished runs found under {roots}")
    per = pd.concat(frames, ignore_index=True)
    per["image_id"] = per["image_id"].astype(str)
    per = per.drop_duplicates(["run", "subset", "image_id"])
    return per, pd.DataFrame(summ).drop_duplicates("run")


def blank_keys(diff):
    """(subset, image_id) of test images whose reference mask has no foreground pixel."""
    b = diff[diff["area_frac"] <= 0]
    return set(zip(b["subset"].astype(str), b["image_id"].astype(str)))


def split_blank(per, keys):
    """Split per-image rows into (rows with a non-blank reference mask, rows with a blank one)."""
    m = np.fromiter(((s, i) in keys for s, i in zip(per["subset"].astype(str), per["image_id"].astype(str))),
                    bool, count=len(per))
    return per[~m].copy(), per[m].copy()


def run_means(per, metric, keys):
    """Mean of a per-image metric for every run and subset (unit of replication = run)."""
    return per.groupby(keys + ["seed", "run", "subset"], dropna=False)[metric].mean().reset_index()


def fmt_ms(x, digits=3, scale=1.0):
    x = np.asarray(x, float) * scale
    if len(x) == 0 or np.all(np.isnan(x)):
        return "–"
    if len(x) == 1:
        return f"{x[0]:.{digits}f}"
    return f"{np.nanmean(x):.{digits}f} ± {np.nanstd(x, ddof=1):.{digits}f}"


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def bootstrap_ci(diff, n=10000, seed=0, alpha=0.05):
    diff = np.asarray(diff, float)
    diff = diff[~np.isnan(diff)]
    if len(diff) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(diff, size=(n, len(diff)), replace=True).mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_test(a, b):
    """Wilcoxon signed-rank test of b - a with the matched-pairs rank-biserial effect size."""
    d = np.asarray(b, float) - np.asarray(a, float)
    d = d[~np.isnan(d)]
    nz = d[d != 0]
    if len(nz) < 5:
        return {"n": len(d), "mean_diff": float(d.mean()) if len(d) else np.nan, "p": np.nan, "r_rb": np.nan}
    ranks = stats.rankdata(np.abs(nz))
    w_pos, w_neg = ranks[nz > 0].sum(), ranks[nz < 0].sum()
    p = stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided").pvalue
    return {"n": len(d), "mean_diff": float(d.mean()), "median_diff": float(np.median(d)), "p": float(p),
            "r_rb": float((w_pos - w_neg) / (w_pos + w_neg))}


def seed_avg(per, keys, metric="dice"):
    """Per-image metric averaged over seeds (pairs images across configurations)."""
    return per.groupby(keys + ["subset", "image_id"])[metric].mean().reset_index()


def write_table(df, out_dir, name, title=""):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=False)
    with open(out_dir / f"{name}.md", "w", encoding="utf-8") as f:
        if title:
            f.write(f"### {title}\n\n")
        f.write(_markdown(df))
    return df


def _markdown(df):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r.values) + " |")
    return "\n".join(lines) + "\n"
